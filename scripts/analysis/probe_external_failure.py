"""Linear probes on frozen DINOv2 features for the external cohort.

Features are the class token and the mean patch token of the pretrained encoder (the last block and the final
norm are applied to the cached depth-11 tokens). Settings:

  A  logistic regression (L2, C = 0.1, balanced class weights) trained on IQ-OTH/NCCD and applied to LIDC-IDRI
  B  15 nearest neighbors (cosine) from IQ-OTH/NCCD
  C  case-grouped five-fold logistic regression within LIDC-IDRI
  D  each cohort standardized with its own statistics, then A
  E  D after removing 1 to 32 directions that separate the two cohorts, then A

For each setting the external Normal-vs-lesion AUC, Benign-vs-Malignant AUC and Macro-F1 are reported, and for A,
D and E also the internal Macro-F1 over the five group-disjoint folds.

    python scripts/analysis/probe_external_failure.py > outputs/analysis/probe_external_failure.md
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--iq-tokens", default="outputs/tokens/vits14/iq_d11.npz")
ap.add_argument("--lidc-tokens", default="outputs/tokens/vits14/lidc_d11.npz")
ap.add_argument("--iq-manifest", default="grouping_and_splits/manifests/iq_image_manifest.csv")
ap.add_argument("--lidc-manifest", default="grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv")
ap.add_argument("--groups", default="grouping_and_splits/pseudo_group_assignments.csv")
ap.add_argument("--split-root", default="grouping_and_splits/splits_sgkf5")
ap.add_argument("--torch-home", default="data/weights/torch")
ap.add_argument("--arch", default="vits14")
args = ap.parse_args()
LAB = {"Benign": 0, "Bengin": 0, "Malignant": 1, "Normal": 2}

hub = Path(args.torch_home) / "hub"
torch.hub.set_dir(str(hub))
model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), f"dinov2_{args.arch}", source="local", pretrained=False)
model.load_state_dict(torch.load(hub / "checkpoints" / f"dinov2_{args.arch}_pretrain.pth", map_location="cpu"))
model.eval()


def feats(path):
    z = np.load(path, allow_pickle=True)
    T = z["tokens"]
    out = []
    with torch.no_grad():
        for i in range(0, len(T), 64):
            x = torch.from_numpy(T[i:i + 64].astype(np.float32))
            for blk in model.blocks[len(model.blocks) - 1:]:
                x = blk(x)
            x = model.norm(x)
            out.append(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(out), [str(i) for i in z["image_id"]]


Xi, idi = feats(args.iq_tokens)
Xl, idl = feats(args.lidc_tokens)
mi = pd.read_csv(args.iq_manifest).set_index("image_id")
ml = pd.read_csv(args.lidc_manifest).set_index("image_id")
yi = np.array([LAB[mi.at[i, "label"]] for i in idi])
yl = np.array([LAB[ml.at[i, "label"]] for i in idl])
case = np.array([str(Path(ml.at[i, "image_path"]).parent) for i in idl])
gm = pd.read_csv(args.groups).set_index("image_id")["pseudo_group_id"] if Path(args.groups).exists() else None


def ext_metrics(P, y):
    les = y != 2
    return (roc_auc_score(les.astype(int), P[:, 0] + P[:, 1]),
            roc_auc_score((y[les] == 1).astype(int), P[les, 1] / (P[les, 0] + P[les, 1] + 1e-9)),
            f1_score(y, P.argmax(1), average="macro"))


def lr():
    return LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)


def internal_cv(X):
    """Macro-F1 pooled over the five released group-disjoint test folds of IQ-OTH/NCCD"""
    pos = {k: j for j, k in enumerate(idi)}
    Y, Pp = [], []
    for k in range(1, 6):
        tr = [pos[i] for i in pd.read_csv(f"{args.split_root}/split{k}/train.csv").image_id if i in pos]
        te = [pos[i] for i in pd.read_csv(f"{args.split_root}/split{k}/test.csv").image_id if i in pos]
        c = lr().fit(X[tr], yi[tr])
        Y.append(yi[te])
        Pp.append(c.predict(X[te]))
    return f1_score(np.concatenate(Y), np.concatenate(Pp), average="macro")


mu, sd = Xi.mean(0), Xi.std(0) + 1e-6
rows = []
Zi, Zl = (Xi - mu) / sd, (Xl - mu) / sd
c = lr().fit(Zi, yi)
rows.append(("A  logistic, IQ -> LIDC (IQ standardization)", *ext_metrics(c.predict_proba(Zl), yl), internal_cv(Zi)))
ni = Zi / np.linalg.norm(Zi, axis=1, keepdims=True)
nl = Zl / np.linalg.norm(Zl, axis=1, keepdims=True)
S = nl @ ni.T
nn = np.argsort(-S, 1)[:, :15]
P = np.stack([(yi[nn] == k).mean(1) for k in range(3)], 1) + 1e-6
P = P / (np.bincount(yi, minlength=3) / len(yi))
P /= P.sum(1, keepdims=True)
rows.append(("B  15-NN (cosine, class-prior balanced), IQ -> LIDC", *ext_metrics(P, yl), float("nan")))
Pc = np.zeros((len(yl), 3))
for tr, te in GroupKFold(5).split(Zl, yl, case):
    Pc[te] = lr().fit(Zl[tr], yl[tr]).predict_proba(Zl[te])
rows.append(("C  ceiling: case-grouped 5-fold logistic inside LIDC", *ext_metrics(Pc, yl), float("nan")))
Ai, Al = (Xi - Xi.mean(0)) / (Xi.std(0) + 1e-6), (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-6)
c = lr().fit(Ai, yi)
rows.append(("D  each cohort standardized by itself, then A", *ext_metrics(c.predict_proba(Al), yl), internal_cv(Ai)))
Wi, Wl = Ai.copy(), Al.copy()
removed = 0
for k in (1, 2, 4, 8, 16, 32):
    while removed < k:
        d = LogisticRegression(C=0.1, max_iter=3000).fit(np.vstack([Wi, Wl]), np.r_[np.zeros(len(Wi)), np.ones(len(Wl))])
        w = d.coef_[0] / np.linalg.norm(d.coef_[0])
        Wi -= np.outer(Wi @ w, w)
        Wl -= np.outer(Wl @ w, w)
        removed += 1
    acc = LogisticRegression(C=0.1, max_iter=3000).fit(np.vstack([Wi, Wl]), np.r_[np.zeros(len(Wi)), np.ones(len(Wl))]).score(
        np.vstack([Wi, Wl]), np.r_[np.zeros(len(Wi)), np.ones(len(Wl))])
    c = lr().fit(Wi, yi)
    rows.append((f"E  D + {k} cohort-identity directions removed (cohort accuracy left {acc:.2f})", *ext_metrics(c.predict_proba(Wl), yl), internal_cv(Wi)))
print("# Linear probes on frozen DINOv2 features\n")
print(f"IQ-OTH/NCCD images: {len(yi)}, LIDC-IDRI slices: {len(yl)} ({len(set(case))} cases)\n")
print("| setting | ext N/L AUC | ext B/M AUC | ext Macro-F1 | internal CV Macro-F1 |\n|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {'' if np.isnan(r[4]) else f'{r[4]:.3f}'} |")
