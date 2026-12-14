r"""Cohort-harmonized pseudo-group learner with partial encoder adaptation (proposed model).

Input: tokens cached after the first --depth blocks (extract_tokens_mid.py). The remaining blocks and the final
layer norm are initialized from the pretrained DINOv2 encoder. The last --ft-blocks of them are trained with
learning rate --ft-lr (weight decay 5e-2) together with the head. Token standardization of an external cohort is
applied to the output tokens of the adapted encoder, with source statistics from the training images.

Model options:
  --pool attn|mean|cls   image embedding from the class token and gated-attention pooled patch tokens
                         (attn), mean-pooled patch tokens (mean) or the class token alone (cls)
  --tokdrop d            patch tokens dropped before pooling during training (default 0.3)
  --patch-drop r         patch-path dropout: the pooled patch vector is zeroed for a fraction r of the
                         training images
  --bag shared|sep|none  shared: the group prediction is an attention-weighted average of the image
                         predictions and is trained with the group label. With sep, a separate group head is trained on
                         attention- and max-pooled image embeddings, and with none, only image labels are used
  --witness q            witness weighting: in Benign and Malignant groups, only the round(q |G|) images with
                         the highest probability of the group label keep full image-loss weight, the others
                         get --wit-low (from epoch --wit-start + 1 on)
  --lidc NAME=TOKENS=MANIFEST    external cohort (repeatable). --lidc-align global|pos|none standardizes
                         its tokens to the statistics of the training images (label-free)

Training: AdamW, cosine schedule, --epochs epochs, average of the weights of the last --swa-epochs epochs,
class-weighted cross-entropy, mini-batches of whole pseudo-groups (random subsets of groups with more than two
images). One run = one split, --seeds seeds. Writes <output>.json with the test and external probabilities of
every seed (image read-out prob_img, group read-out prob_bag).

    python src/classification/train_pseudogroup.py --tokens outputs/tokens/vits14/iq_d11.npz --depth 11 \
        --ft-blocks 1 --ft-lr 5e-5 --torch-home data/weights/torch --split-dir grouping_and_splits/splits_sgkf5/split1 \
        --pool attn --bag shared --witness 0.5 --patch-drop 0.5 \
        --lidc lidc=outputs/tokens/vits14/lidc_d11.npz=grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --output outputs/classification/proposed/split1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

LAB = {"Benign": 0, "Bengin": 0, "Malignant": 1, "Normal": 2}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tokens", required=True, type=Path)
ap.add_argument("--aug-tokens", nargs="*", default=[], type=Path)
ap.add_argument("--split-dir", required=True, type=Path)
ap.add_argument("--pool", default="attn", choices=["cls", "mean", "attn"])
ap.add_argument("--bag", default="shared", choices=["none", "sep", "shared"])
ap.add_argument("--witness", type=float, default=0.0)
ap.add_argument("--wit-low", type=float, default=0.2)
ap.add_argument("--wit-start", type=int, default=5)
ap.add_argument("--patch-drop", type=float, default=0.0)
ap.add_argument("--lidc", action="append", default=[], help="NAME=TOKENS.npz=MANIFEST.csv")
ap.add_argument("--lidc-align", default="global", choices=["none", "global", "pos"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--swa-epochs", type=int, default=10)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--tokdrop", type=float, default=0.3)
ap.add_argument("--depth", type=int, default=10)
ap.add_argument("--l2sp", type=float, default=0.0, help="L2-SP: penalty weight on squared distance of fine-tuned encoder weights to the pretrained weights")
ap.add_argument("--seed-offset", type=int, default=0, help="run seeds offset..offset+seeds-1")
ap.add_argument("--ft-blocks", type=int, default=1)
ap.add_argument("--ft-lr", type=float, default=1e-5)
ap.add_argument("--torch-home", type=Path, default=Path("data/weights/torch"))
ap.add_argument("--output", required=True, type=Path)
ap.add_argument("--save-ckpt", type=Path, default=None,
                help="folder for the averaged weights of every seed (<split>_s<seed>.pt)")
ap.add_argument("--eval-ckpt", type=Path, default=None,
                help="folder with weights saved by --save-ckpt. Training is skipped and the saved weights are evaluated")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
CONFIG = {k: ([str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v)
          for k, v in vars(args).items()}
dev = torch.device(args.device)


def load(path):
    Z = np.load(path, allow_pickle=True)
    return torch.tensor(Z["tokens"]), [str(i) for i in Z["image_id"]]      # float16 (N, 257, d)


X0, ids0 = load(args.tokens)
POS = {k: i for i, k in enumerate(ids0)}
D_IN = X0.shape[-1]
EXT, EXT_IDS = {}, {}
for spec in args.lidc:
    name, tok, man = spec.split("=")
    XL, lid = load(tok)
    m = pd.read_csv(man).set_index("image_id")
    y = np.array([LAB[m.label[i]] for i in lid])
    g = pd.factorize(pd.Series(["/".join(m.image_path[i].split("/")[:2]) for i in lid]))[0] + 10 ** 6
    EXT_IDS[name] = list(lid)
    EXT[name] = (XL, y, g)

hub = args.torch_home / "hub"
torch.hub.set_dir(str(hub))
_enc = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), "dinov2_vits14", source="local", pretrained=False)
_enc.load_state_dict(torch.load(hub / "checkpoints" / "dinov2_vits14_pretrain.pth", map_location="cpu"))
PRE_STATE = {"blocks": [b.state_dict() for b in _enc.blocks[args.depth:]], "norm": _enc.norm.state_dict()}
_BLOCK_TEMPLATE = _enc.blocks[args.depth:]
_NORM_TEMPLATE = _enc.norm


def split(part):
    df = pd.read_csv(args.split_dir / f"{part}.csv")
    return np.array([POS[i] for i in df["image_id"]]), df["pseudo_group_id"].to_numpy(), df["label_index"].astype(int).to_numpy()


class GatedAttn(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)

    def scores(self, x):
        return self.w(torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))).squeeze(-1)

    def forward(self, x, mask=None):
        a = self.scores(x)
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
        a = torch.softmax(a, -1)
        return (a.unsqueeze(-1) * x).sum(1), a


class Model(nn.Module):
    def __init__(self, d=128, p=0.25):
        super().__init__()
        import copy
        self.tail = copy.deepcopy(_BLOCK_TEMPLATE)
        self.norm = copy.deepcopy(_NORM_TEMPLATE)
        for b, st in zip(self.tail, PRE_STATE["blocks"]):
            b.load_state_dict(st)
        self.norm.load_state_dict(PRE_STATE["norm"])
        n_frozen = len(self.tail) - args.ft_blocks
        for b in list(self.tail)[:n_frozen]:
            for q in b.parameters():
                q.requires_grad_(False)
        if args.ft_blocks == 0:
            for q in self.norm.parameters():
                q.requires_grad_(False)
        self.cp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
        if args.pool != "cls":
            self.pp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
            self.pool = GatedAttn(d)
        self.emb = nn.Sequential(nn.Linear(d if args.pool == "cls" else 2 * d, d), nn.GELU(), nn.Dropout(p))
        self.head_img = nn.Linear(d, 3)
        self.bag_pool = GatedAttn(d)
        if args.bag == "sep":
            self.head_bag = nn.Linear(2 * d, 3)

    def encode(self, x):
        """cached depth-k tokens -> output class and patch tokens"""
        x = x.float()
        n_frozen = len(self.tail) - args.ft_blocks
        with torch.no_grad():
            for b in list(self.tail)[:n_frozen]:
                x = b(x)
        for b in list(self.tail)[n_frozen:]:
            x = b(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:]

    def embed(self, cls, pat, tokdrop=0.0):
        c = self.cp(cls)
        if args.pool == "cls":
            return self.emb(c)
        h = self.pp(pat)
        mask = (torch.rand(h.shape[:2], device=h.device) > tokdrop) if tokdrop > 0 else None
        if args.pool == "mean":
            m = torch.ones(h.shape[:2], device=h.device) if mask is None else mask.float()
            v = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        else:
            v, _ = self.pool(h, mask)
        if self.training and args.patch_drop > 0:
            v = v * (torch.rand(v.shape[0], 1, device=v.device) > args.patch_drop).float()
        return self.emb(torch.cat([v, c], -1))

    def forward(self, cls, pat, gid, tokdrop=0.0):
        e = self.embed(cls, pat, tokdrop)
        z = self.head_img(e)
        if args.bag == "none":
            return z, None
        out = []
        for g in range(int(gid.max()) + 1):
            m = gid == g
            if args.bag == "sep":
                v, _ = self.bag_pool(e[m].unsqueeze(0))
                out.append(F.log_softmax(self.head_bag(torch.cat([v[0], e[m].max(0).values])), -1))
            else:
                a = torch.softmax(self.bag_pool.scores(e[m]), 0)
                out.append(torch.log((a[:, None] * torch.softmax(z[m], 1)).sum(0) + 1e-8))
        return z, torch.stack(out)


def batches(idx, gid, rng, max_imgs=96, train=True):
    groups = {}
    for i, g in zip(idx, gid):
        groups.setdefault(g, []).append(i)
    keys = list(groups)
    if train:
        rng.shuffle(keys)
    cur, out = [], []
    for g in keys:
        mem = groups[g]
        if train and len(mem) > 2:
            mem = list(rng.choice(mem, rng.integers(2, len(mem) + 1), replace=False))
        if cur and sum(len(m) for _, m in cur) + len(mem) > max_imgs:
            out.append(cur)
            cur = []
        cur.append((g, mem))
    if cur:
        out.append(cur)
    return out


def run(model, b, X, tokdrop, rng=None, align=None):
    ids = [i for _, m in b for i in m]
    gid = torch.tensor([k for k, (_, m) in enumerate(b) for _ in m], device=dev)
    cls, pat = model.encode(X[ids].to(dev))
    if align is not None:                                   # target -> source token statistics
        (mc, sc, mp, sp), (mcs, scs, mps, sps) = align
        cls = (cls - mc) / sc * scs + mcs
        pat = (pat - mp) / sp * sps + mps
    return ids, gid, model(cls, pat, gid, tokdrop)


def token_stats(model, idx, X):
    model.eval()
    C, S, S2, n = [], 0, 0, 0
    with torch.no_grad():
        for i in range(0, len(idx), 128):
            c, p = model.encode(X[idx[i:i + 128]].to(dev))
            C.append(c)
            f = p.reshape(-1, p.shape[-1])
            S = S + f.sum(0)
            S2 = S2 + (f ** 2).sum(0)
            n += f.shape[0]
    C = torch.cat(C)
    mp = S / n
    sp = (S2 / n - mp ** 2).clamp(min=1e-12).sqrt()
    return C.mean(0), C.std(0) + 1e-6, mp, sp + 1e-6


def predict(model, idx, gid, X, align=None):
    model.eval()
    Pi, Pb = {}, {}
    with torch.no_grad():
        for b in batches(idx, gid, None, max_imgs=512, train=False):
            ids, g, (z, lb) = run(model, b, X, 0.0, align=align)
            pi = torch.softmax(z, 1).cpu().numpy()
            pb = lb.exp().cpu().numpy()[g.cpu().numpy()] if lb is not None else pi
            for i, p, q in zip(ids, pi, pb):
                Pi[i], Pb[i] = p, q
    return np.array([Pi[i] for i in idx]), np.array([Pb[i] for i in idx])


def gmean(P, g):
    out = np.empty_like(P)
    for u in np.unique(g):
        m = g == u
        out[m] = P[m].mean(0)
    return out


mf1 = lambda y, p: float(f1_score(y, p.argmax(1), average="macro"))
TR, VA, TE = split("train"), split("val"), split("test")
lab = dict(zip(TR[0], TR[2]))
cw = np.bincount(TR[2], minlength=3).astype(np.float32)
cw = np.sqrt(cw.sum() / (3 * cw))
cw = torch.tensor(cw / cw.mean(), device=dev)
res = []
for seed in range(args.seed_offset, args.seed_offset + args.seeds):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(args.dim).to(dev)
    enc_params = [q for q in list(model.tail.parameters()) + list(model.norm.parameters()) if q.requires_grad]
    enc_ids = {id(q) for q in enc_params}
    head_params = [q for q in model.parameters() if q.requires_grad and id(q) not in enc_ids]
    groups = [{"params": head_params, "lr": args.lr, "weight_decay": 1e-2}]
    if enc_params:
        groups.append({"params": enc_params, "lr": args.ft_lr, "weight_decay": 5e-2})
    opt = torch.optim.AdamW(groups)
    if args.l2sp > 0:                                        # anchor fine-tuned weights to the pretrained ones
        for g_ in opt.param_groups[1:]:
            g_["weight_decay"] = 0.0
        anchor = [(q, q.detach().clone()) for q in enc_params]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    state, nsw = None, 0
    for ep in range(0 if args.eval_ckpt is not None else args.epochs):
        model.train()
        for b in batches(TR[0], TR[1], rng):
            ids, g, (z, lb) = run(model, b, X0, args.tokdrop, rng)
            yy = torch.tensor([lab[i] for i in ids], device=dev)
            if args.witness > 0 and ep >= args.wit_start:
                with torch.no_grad():
                    pz = torch.softmax(z, 1).gather(1, yy[:, None]).squeeze(1)
                    wi = torch.ones(len(ids), device=dev)
                    for k in range(len(b)):
                        sel = (g == k).nonzero().squeeze(1)
                        if int(yy[sel[0]]) == 2 or len(sel) < 2:
                            continue
                        keep = max(1, int(round(args.witness * len(sel))))
                        wi[sel[pz[sel].argsort(descending=True)[keep:]]] = args.wit_low
                loss = (F.cross_entropy(z, yy, weight=cw, reduction="none") * wi).sum() / (cw[yy] * wi).sum()
            else:
                loss = F.cross_entropy(z, yy, weight=cw)
            if lb is not None:
                yb = torch.tensor([lab[m[0]] for _, m in b], device=dev)
                loss = loss + F.nll_loss(lb, yb, weight=cw)
            if args.l2sp > 0:
                loss = loss + args.l2sp * sum(((q - q0) ** 2).sum() for q, q0 in anchor)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep >= args.epochs - args.swa_epochs:             # SWA over the last epochs
            cur = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
            nsw += 1
            state = cur if state is None else {k: state[k] + (cur[k] - state[k]) / nsw for k in state}
    if args.eval_ckpt is not None:
        state = torch.load(args.eval_ckpt / f"{args.split_dir.name}_s{seed}.pt", map_location="cpu")["state_dict"]
    model.load_state_dict(state)
    if args.save_ckpt is not None:
        args.save_ckpt.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": state, "config": CONFIG, "split": args.split_dir.name, "seed": seed},
                   args.save_ckpt / f"{args.split_dir.name}_s{seed}.pt")
    Ti, Tb = predict(model, TE[0], TE[1], X0)
    r = {"split": args.split_dir.name, "seed": seed, "prob_img": Ti.tolist(), "prob_bag": Tb.tolist(),
         "y": TE[2].tolist(), "groups": TE[1].tolist(), "ext": {},
         "test_image_ids": [ids0[i] for i in TE[0]], "config": CONFIG}
    msg = f"{args.split_dir.name} s{seed} img {mf1(TE[2], Ti):.3f} img+gmean {mf1(TE[2], .5 * Ti + .5 * gmean(Ti, TE[1])):.3f} bag {mf1(TE[2], Tb):.3f}"
    src = token_stats(model, TR[0], X0) if args.lidc_align != "none" else None
    for name, (XL, y, g) in EXT.items():
        al = (token_stats(model, np.arange(len(y)), XL), src) if src is not None else None
        Li, Lb = predict(model, np.arange(len(y)), g, XL, align=al)
        r["ext"][name] = {"prob_img": Li.tolist(), "prob_bag": Lb.tolist(), "y": y.tolist(), "groups": g.tolist(),
                          "image_ids": EXT_IDS[name]}
        msg += f" | {name} img {mf1(y, Li):.3f} img+gmean {mf1(y, .5 * Li + .5 * gmean(Li, g)):.3f} bag {mf1(y, Lb):.3f}"
    print(msg, flush=True)
    res.append(r)
args.output.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(args.output, "w"))
