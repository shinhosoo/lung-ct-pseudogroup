r"""Multiple-instance learning baselines on frozen, harmonized DINOv2 tokens.

ABMIL, CLAM-SB, DSMIL and TransMIL are trained with the protocol of train_pseudogroup_frozen.py: same tokens,
splits and label-free token standardization (training-image statistics), AdamW (lr 3e-4, weight decay 1e-2),
cosine schedule, 40 epochs, weight average of the last 10 epochs, class weights, group subsampling, three seeds.

  --agg abmil     gated-attention MIL (Ilse et al., 2018)
  --agg clam      CLAM-SB (Lu et al., 2021): gated attention and instance-level clustering of the k most and
                  least attended instances. Loss 0.7 bag + 0.3 instance (cross-entropy)
  --agg dsmil     DSMIL (Li et al., 2021): max-pooling instance stream and attention to the critical instance.
                  Loss 0.5 bag + 0.5 max-instance. Prediction = mean of the probabilities of both streams
  --agg transmil  TransMIL (Shao et al., 2021): class token, two transformer layers and PPEG on a square grid,
                  with exact multi-head attention (bags have at most 257 instances)

  --level group   bag = pseudo-group, instances = image embeddings from the image encoder of
                  train_pseudogroup_frozen.py. Trained with group labels. Every image receives the prediction of
                  its pseudo-group
  --level patch   bag = image, instances = class token and 256 patch tokens. Trained with image labels.
                  prob_bag is the mean image prediction of the pseudo-group

Output: <output>.json in the format of train_pseudogroup_frozen.py.

    python src/classification/train_mil_baselines.py --agg transmil --level group --patch-drop 0.5 \
        --tokens outputs/tokens/vits14/iq.npz --split-dir grouping_and_splits/splits_sgkf5/split1 \
        --lidc lidc=outputs/tokens/vits14/lidc.npz=grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --output outputs/classification/mil/transmil_group/split1.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

LAB = {"Benign": 0, "Bengin": 0, "Malignant": 1, "Normal": 2}
C = 3

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--agg", required=True, choices=["abmil", "clam", "dsmil", "transmil"])
ap.add_argument("--level", default="group", choices=["group", "patch"])
ap.add_argument("--tokens", required=True, type=Path)
ap.add_argument("--split-dir", required=True, type=Path)
ap.add_argument("--patch-drop", type=float, default=0.0, help="patch-path dropout of the image encoder (--level group)")
ap.add_argument("--tokdrop", type=float, default=0.3)
ap.add_argument("--clam-k", type=int, default=8, help="CLAM k_sample (capped at half the bag size)")
ap.add_argument("--lidc", action="append", default=[], help="NAME=TOKENS.npz=MANIFEST.csv")
ap.add_argument("--lidc-align", default="global", choices=["none", "global", "pos"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--seed-offset", type=int, default=0)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--swa-epochs", type=int, default=10)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--lr", type=float, default=3e-4)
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
D_IN = CLS0.shape[1]


def split(part):
    df = pd.read_csv(args.split_dir / f"{part}.csv")
    return np.array([POS[i] for i in df["image_id"]]), df["pseudo_group_id"].to_numpy(), df["label_index"].astype(int).to_numpy()


TR, VA, TE = split("train"), split("val"), split("test")
CLS_S, PAT_S = CLS0[TR[0]], PAT0[TR[0]]                     # source statistics: training images only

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


# MIL heads
# Every head takes instances x (B, n, d) and a validity mask (B, n) and returns
# (logits used for the bag loss, predicted probabilities, auxiliary loss given bag labels y).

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


class ABMIL(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.att, self.cls = GatedAttn(d), nn.Linear(d, C)

    def forward(self, x, mask, y=None):
        v, _ = self.att(x, mask)
        z = self.cls(v)
        return z, torch.softmax(z, -1), z.new_zeros(())


class CLAMSB(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.att, self.cls, self.k = GatedAttn(d), nn.Linear(d, C), k
        self.inst = nn.ModuleList([nn.Linear(d, 2) for _ in range(C)])

    def forward(self, x, mask, y=None):
        v, a = self.att(x, mask)
        z = self.cls(v)
        aux = z.new_zeros(())
        if y is not None:
            terms = []
            for b in range(x.shape[0]):
                valid = mask[b].nonzero().squeeze(1)
                k = min(self.k, len(valid) // 2)
                if k < 1:
                    continue
                order = valid[a[b, valid].argsort(descending=True)]
                top, bot = order[:k], order[-k:]
                for c in range(C):
                    if c == int(y[b]):                         # in-class: top-k positive, bottom-k negative
                        inst = torch.cat([x[b, top], x[b, bot]])
                        tgt = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(x.device)
                    else:                                       # out-of-class: top-k negative
                        inst, tgt = x[b, top], torch.zeros(k, dtype=torch.long, device=x.device)
                    terms.append(F.cross_entropy(self.inst[c](inst), tgt))
            if terms:
                aux = torch.stack(terms).mean()
        return z, torch.softmax(z, -1), aux


class DSMIL(nn.Module):
    def __init__(self, d, dq=128, p=0.0):
        super().__init__()
        self.icls = nn.Linear(d, C)
        self.q = nn.Sequential(nn.Linear(d, dq), nn.ReLU(), nn.Linear(dq, dq), nn.Tanh())
        self.v = nn.Sequential(nn.Dropout(p), nn.Linear(d, d))
        self.fcc = nn.Conv1d(C, C, kernel_size=d)
        self.dq = dq

    def forward(self, x, mask, y=None):
        s = self.icls(x)                                        # (B, n, C) instance scores
        s_m = s.masked_fill(~mask[..., None], -1e4)
        zmax = s_m.max(1).values                                # (B, C) max-pooling stream
        crit = s_m.argmax(1)                                    # (B, C) critical instance per class
        Q = self.q(x)                                           # (B, n, dq)
        qm = torch.gather(Q, 1, crit[..., None].expand(-1, -1, Q.shape[-1]))   # (B, C, dq)
        A = (Q @ qm.transpose(1, 2)) / math.sqrt(self.dq)       # (B, n, C)
        A = torch.softmax(A.masked_fill(~mask[..., None], -1e4), 1)
        Bm = A.transpose(1, 2) @ self.v(x)                      # (B, C, d)
        z = self.fcc(Bm).squeeze(-1)                            # (B, C)
        prob = 0.5 * torch.softmax(z, -1) + 0.5 * torch.softmax(zmax, -1)
        aux = F.cross_entropy(zmax, y, weight=CW) if y is not None else z.new_zeros(())
        return z, prob, aux


class TransLayer(nn.Module):
    def __init__(self, d, heads=8, p=0.1):
        super().__init__()
        self.norm, self.attn = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)

    def forward(self, x, pad=None):
        h = self.norm(x)
        return x + self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]


class PPEG(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.p7 = nn.Conv2d(d, d, 7, 1, 3, groups=d)
        self.p5 = nn.Conv2d(d, d, 5, 1, 2, groups=d)
        self.p3 = nn.Conv2d(d, d, 3, 1, 1, groups=d)

    def forward(self, x, H):
        B, _, d = x.shape
        cls, feat = x[:, :1], x[:, 1:]
        f = feat.transpose(1, 2).reshape(B, d, H, H)
        f = f + self.p7(f) + self.p5(f) + self.p3(f)
        return torch.cat([cls, f.flatten(2).transpose(1, 2)], 1)


class TransMIL(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.l1, self.ppeg, self.l2 = TransLayer(d), PPEG(d), TransLayer(d)
        self.norm, self.cls = nn.LayerNorm(d), nn.Linear(d, C)

    def forward(self, x, mask, y=None):
        B, n, d = x.shape
        x = x * mask[..., None].float()
        H = int(math.ceil(math.sqrt(n)))
        add = H * H - n
        x = torch.cat([x, x[:, :add]], 1)                       # square grid by repeating the first instances
        m = torch.cat([mask, mask[:, :add]], 1)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~m], 1)
        x = self.l1(x, pad)
        x = self.ppeg(x, H)
        x = self.l2(x, pad)
        z = self.cls(self.norm(x[:, 0]))
        return z, torch.softmax(z, -1), z.new_zeros(())


def make_head(d):
    return {"abmil": lambda: ABMIL(d), "clam": lambda: CLAMSB(d, args.clam_k),
            "dsmil": lambda: DSMIL(d), "transmil": lambda: TransMIL(d)}[args.agg]()


AUX_W = {"abmil": (1.0, 0.0), "clam": (0.7, 0.3), "dsmil": (0.5, 0.5), "transmil": (1.0, 0.0)}[args.agg]


class Model(nn.Module):
    def __init__(self, d=128, p=0.25):
        super().__init__()
        self.cp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
        self.pp = nn.Sequential(nn.LayerNorm(D_IN), nn.Linear(D_IN, d), nn.GELU(), nn.Dropout(p))
        if args.level == "group":                               # image encoder of train_pseudogroup_frozen.py
            self.pool = GatedAttn(d)
            self.emb = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p))
        self.head = make_head(d)

    def embed(self, cls, pat, tokdrop):
        c, h = self.cp(cls), self.pp(pat)
        mask = (torch.rand(h.shape[:2], device=h.device) > tokdrop) if tokdrop > 0 else None
        v, _ = self.pool(h, mask)
        if self.training and args.patch_drop > 0:
            v = v * (torch.rand(v.shape[0], 1, device=v.device) > args.patch_drop).float()
        return self.emb(torch.cat([v, c], -1))

    def forward(self, cls, pat, gid, tokdrop=0.0, yb=None):
        """returns (bag logits, bag probabilities, auxiliary loss). Bags are groups or images"""
        if args.level == "patch":
            x = torch.cat([self.cp(cls)[:, None], self.pp(pat)], 1)               # (B, 257, d)
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            if tokdrop > 0:
                mask[:, 1:] = torch.rand(pat.shape[:2], device=x.device) > tokdrop
            return self.head(x, mask, yb)
        e = self.embed(cls, pat, tokdrop)
        zs, ps, aux = [], [], []
        for k in range(int(gid.max()) + 1):
            m = gid == k
            z, p, a = self.head(e[m][None], torch.ones(1, int(m.sum()), dtype=torch.bool, device=e.device),
                                None if yb is None else yb[k:k + 1])
            zs.append(z[0])
            ps.append(p[0])
            aux.append(a)
        return torch.stack(zs), torch.stack(ps), torch.stack(aux).mean()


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


def gmean(P, g):
    out = np.empty_like(P)
    for u in np.unique(g):
        m = g == u
        out[m] = P[m].mean(0)
    return out


def predict(model, idx, gid, Cs, Ps):
    model.eval()
    Pi = {}
    with torch.no_grad():
        for b in batches(idx, gid, None, max_imgs=512, train=False):
            ids = [i for _, m in b for i in m]
            g = torch.tensor([k for k, (_, m) in enumerate(b) for _ in m], device=dev)
            _, p, _ = model(Cs[ids].to(dev), Ps[ids].to(dev), g, 0.0)
            p = p.cpu().numpy()
            if args.level == "group":
                p = p[g.cpu().numpy()]
            for i, q in zip(ids, p):
                Pi[i] = q
    P = np.array([Pi[i] for i in idx])
    if args.level == "group":
        return P, P                                            # every image carries its group prediction
    return P, gmean(P, gid)


mf1 = lambda y, p: float(f1_score(y, p.argmax(1), average="macro"))
lab = dict(zip(TR[0], TR[2]))
cw = np.bincount(TR[2], minlength=3).astype(np.float32)
cw = np.sqrt(cw.sum() / (3 * cw))
CW = torch.tensor(cw / cw.mean(), device=dev)
res = []
for seed in range(args.seed_offset, args.seed_offset + args.seeds):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Model(args.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    state, nsw = None, 0
    for ep in range(0 if args.eval_ckpt is not None else args.epochs):
        model.train()
        for b in batches(TR[0], TR[1], rng):
            ids = [i for _, m in b for i in m]
            g = torch.tensor([k for k, (_, m) in enumerate(b) for _ in m], device=dev)
            if args.level == "group":
                yb = torch.tensor([lab[m[0]] for _, m in b], device=dev)
            else:
                yb = torch.tensor([lab[i] for i in ids], device=dev)
            z, _, aux = model(CLS0[ids].to(dev), PAT0[ids].to(dev), g, args.tokdrop, yb)
            loss = AUX_W[0] * F.cross_entropy(z, yb, weight=CW) + AUX_W[1] * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep >= args.epochs - args.swa_epochs:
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
    r = {"split": args.split_dir.name, "seed": seed, "agg": args.agg, "level": args.level,
         "prob_img": Ti.tolist(), "prob_bag": Tb.tolist(), "y": TE[2].tolist(), "groups": TE[1].tolist(), "ext": {},
         "test_image_ids": [ids0[i] for i in TE[0]], "config": CONFIG}
    msg = f"{args.split_dir.name} {args.agg}/{args.level} s{seed} img {mf1(TE[2], Ti):.3f} bag {mf1(TE[2], Tb):.3f}"
    for name, (LC, LP, y, g) in EXT.items():
        Li, Lb = predict(model, np.arange(len(y)), g, LC, LP)
        r["ext"][name] = {"prob_img": Li.tolist(), "prob_bag": Lb.tolist(), "y": y.tolist(), "groups": g.tolist(),
                          "image_ids": EXT_IDS[name]}
        msg += f" | {name} img {mf1(y, Li):.3f} bag {mf1(y, Lb):.3f}"
    print(msg, flush=True)
    res.append(r)
args.output.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(args.output, "w"))
