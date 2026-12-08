r"""Linear probe of the harmonization steps.

A multinomial logistic regression on frozen DINOv2 features (class token concatenated with the mean patch
token) is trained on the training images of each of the five group-disjoint folds of IQ-OTH/NCCD and applied to
all slices of the external LIDC-IDRI cohort. With --align global, the external class and patch tokens are
standardized per dimension to the IQ-OTH/NCCD statistics before pooling. Prints the external Macro-F1
(mean and SD over folds) and the predicted class counts.

    python src/classification/probe_harmonization.py --iq-tokens IQ.npz --lidc-tokens LIDC.npz \
        --lidc-manifest grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv --align global --name step
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

LAB = {"Bengin": 0, "Benign": 0, "Malignant": 1, "Normal": 2, "benign": 0, "malignant": 1, "normal": 2}
ap = argparse.ArgumentParser()
ap.add_argument("--iq-tokens", required=True, type=Path)
ap.add_argument("--lidc-tokens", required=True, type=Path)
ap.add_argument("--lidc-manifest", required=True, type=Path)
ap.add_argument("--split-root", default=Path("grouping_and_splits/splits_sgkf5"), type=Path)
ap.add_argument("--align", default="none", choices=["none", "global"])
ap.add_argument("--name", default="")
args = ap.parse_args()


def load(p):
    Z = np.load(p, allow_pickle=True)
    return Z["cls"].astype(np.float32), Z["patch"].astype(np.float32), [str(i) for i in Z["image_id"]]


IC, IP, iid = load(args.iq_tokens)
LC, LP, lid = load(args.lidc_tokens)
if args.align == "global":
    LC = (LC - LC.mean(0)) / (LC.std(0) + 1e-6) * IC.std(0) + IC.mean(0)
    fl, fi = LP.reshape(-1, LP.shape[-1]), IP.reshape(-1, IP.shape[-1])
    LP = (LP - fl.mean(0)) / (fl.std(0) + 1e-6) * fi.std(0) + fi.mean(0)
XI = np.concatenate([IC, IP.mean(1)], 1)
XL = np.concatenate([LC, LP.mean(1)], 1)
man = pd.read_csv(args.lidc_manifest).set_index("image_id")
yl = np.array([LAB[man.label[i]] for i in lid])
pos = {k: i for i, k in enumerate(iid)}

f1s, counts = [], []
for k in range(1, 6):
    tr = pd.read_csv(args.split_root / f"split{k}" / "train.csv")
    idx = np.array([pos[str(i)] for i in tr["image_id"]])
    sc = StandardScaler().fit(XI[idx])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(sc.transform(XI[idx]), tr["label_index"].astype(int))
    p = clf.predict(sc.transform(XL))
    f1s.append(f1_score(yl, p, average="macro"))
    counts.append(np.bincount(p, minlength=3))
c = np.mean(counts, 0)
print(f"| {args.name} | {np.mean(f1s):.3f} ± {np.std(f1s):.3f} | {c[0]:.0f} / {c[1]:.0f} / {c[2]:.0f} | true {np.bincount(yl, minlength=3).tolist()} |")
