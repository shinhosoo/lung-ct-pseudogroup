r"""Cohort-harmonized pseudo-group learner on frozen DINOv2 tokens (frozen-encoder variant and the
comparison models that share its head).

Input: tokens from extract_tokens.py.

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
  --aug-tokens           additional token sets (extract_tokens.py --aug-views). One set is drawn per image
                         and step

    python src/classification/train_pseudogroup_frozen.py --tokens outputs/tokens/vits14/iq.npz \
        --split-dir grouping_and_splits/splits_sgkf5/split1 --pool attn --bag shared --witness 0.5 --patch-drop 0.5 \
        --lidc lidc=outputs/tokens/vits14/lidc.npz=grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --output outputs/classification/frozen/split1.json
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
    return torch.tensor(Z["cls"].astype(np.float32)), torch.tensor(Z["patch"].astype(np.float32)), [str(i) for i in Z["image_id"]]


CLS0, PAT0, ids0 = load(args.tokens)
POS = {k: i for i, k in enumerate(ids0)}
VIEWS = [(CLS0, PAT0)] + [load(p)[:2] for p in args.aug_tokens]
D_IN = CLS0.shape[1]

# Source statistics for target token standardization, from the training images of this split only
_TRI = np.array([POS[i] for i in pd.read_csv(args.split_dir / "train.csv")["image_id"]])
CLS_S, PAT_S = CLS0[_TRI], PAT0[_TRI]

EXT, EXT_IDS = {}, {}
for spec in args.lidc:
    name, tok, man = spec.split("=")
    LC, LP, lid = load(tok)
    m = pd.read_csv(man).set_index("image_id")
    y = np.array([LAB[m.label[i]] for i in lid])
    g = pd.factorize(pd.Series(["/".join(m.image_path[i].split("/")[:2]) for i in lid]))[0] + 10 ** 6
    if args.lidc_align == "global":
        LC = (LC - LC.mean(0)) / (LC.std(0) + 1e-6) * CLS_S.std(0) + CLS_S.mean(0)
        fp, sp = LP.reshape(-1, LP.shape[-1]), PAT_S.reshape(-1, PAT_S.shape[-1])
        LP = (LP - fp.mean(0)) / (fp.std(0) + 1e-6) * sp.std(0) + sp.mean(0)
    elif args.lidc_align == "pos":
        LC = (LC - LC.mean(0)) / (LC.std(0) + 1e-6) * CLS_S.std(0) + CLS_S.mean(0)
        LP = (LP - LP.mean(0)) / (LP.std(0) + 1e-6) * PAT_S.std(0) + PAT_S.mean(0)
    EXT_IDS[name] = list(lid)
    EXT[name] = (LC, LP, y, g)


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
        self.cp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
        if args.pool != "cls":
            self.pp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
            self.pool = GatedAttn(d)
        self.emb = nn.Sequential(nn.Linear(d if args.pool == "cls" else 2 * d, d), nn.GELU(), nn.Dropout(p))
        self.head_img = nn.Linear(d, 3)
        self.bag_pool = GatedAttn(d)
        if args.bag == "sep":
            self.head_bag = nn.Linear(2 * d, 3)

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


def run(model, b, C, P, tokdrop, rng=None):
    ids = [i for _, m in b for i in m]
    gid = torch.tensor([k for k, (_, m) in enumerate(b) for _ in m], device=dev)
    if rng is not None and len(VIEWS) > 1:                 # one random intensity view per image
        v = rng.integers(0, len(VIEWS), len(ids))
        cls = torch.stack([VIEWS[k][0][i] for k, i in zip(v, ids)])
        pat = torch.stack([VIEWS[k][1][i] for k, i in zip(v, ids)])
    else:
        cls, pat = C[ids], P[ids]
    return ids, gid, model(cls.to(dev), pat.to(dev), gid, tokdrop)


def predict(model, idx, gid, C, P):
    model.eval()
    Pi, Pb = {}, {}
    with torch.no_grad():
        for b in batches(idx, gid, None, max_imgs=4096, train=False):
            ids, g, (z, lb) = run(model, b, C, P, 0.0)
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
for seed in range(args.seeds):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(args.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    state, nsw = None, 0
    for ep in range(0 if args.eval_ckpt is not None else args.epochs):
        model.train()
        for b in batches(TR[0], TR[1], rng):
            ids, g, (z, lb) = run(model, b, CLS0, PAT0, args.tokdrop, rng)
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
    Ti, Tb = predict(model, TE[0], TE[1], CLS0, PAT0)
    r = {"split": args.split_dir.name, "seed": seed, "prob_img": Ti.tolist(), "prob_bag": Tb.tolist(),
         "y": TE[2].tolist(), "groups": TE[1].tolist(), "ext": {},
         "test_image_ids": [ids0[i] for i in TE[0]], "config": CONFIG}
    msg = f"{args.split_dir.name} s{seed} img {mf1(TE[2], Ti):.3f} img+gmean {mf1(TE[2], .5 * Ti + .5 * gmean(Ti, TE[1])):.3f} bag {mf1(TE[2], Tb):.3f}"
    for name, (LC, LP, y, g) in EXT.items():
        Li, Lb = predict(model, np.arange(len(y)), g, LC, LP)
        r["ext"][name] = {"prob_img": Li.tolist(), "prob_bag": Lb.tolist(), "y": y.tolist(), "groups": g.tolist(),
                          "image_ids": EXT_IDS[name]}
        msg += f" | {name} img {mf1(y, Li):.3f} img+gmean {mf1(y, .5 * Li + .5 * gmean(Li, g)):.3f} bag {mf1(y, Lb):.3f}"
    print(msg, flush=True)
    res.append(r)
args.output.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(args.output, "w"))
