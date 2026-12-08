r"""Global slice descriptors and the external lesion score.

Uses existing predictions. For every IQ-OTH/NCCD test image of the five folds and every LIDC-IDRI slice, a few
descriptors are computed from the image and related to the class and to the lesion score P(Benign) + P(Malignant)
of the given runs (seed and fold ensemble, group read-out by default).

  lung_frac    aerated area inside the body divided by the body area
  dense_frac   bright area (soft tissue, vessels, bone) inside the body divided by the body area
  body_frac    body area divided by the image area
  mean_body    mean gray level inside the body
  edge         mean gradient magnitude inside the lungs

For LIDC-IDRI the z position and the slice thickness from plan.csv are added. The output lists the descriptor
means by cohort and class, the Normal-vs-lesion AUC of each descriptor in both cohorts, the Spearman correlation
of each descriptor with the lesion score among the LIDC-IDRI slices (all, Normal, lesion), and the Normal-vs-lesion
AUC of the runs after matching Normal and lesion slices on one descriptor.

    python scripts/analysis/diagnose_normal_inversion.py --runs outputs/classification/proposed \
        outputs/classification/mil/clam_group > outputs/analysis/diagnose_normal_inversion.md
"""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--readout", default="prob_bag", choices=["prob_bag", "prob_img"])
ap.add_argument("--iq-manifest", default="grouping_and_splits/manifests/iq_image_manifest.csv")
ap.add_argument("--iq-root", default="data/The IQ-OTHNCCD lung cancer dataset")
ap.add_argument("--lidc-manifest", default="grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv")
ap.add_argument("--lidc-root", default="data/LIDC-IDRI-rebuilt")
ap.add_argument("--lidc-plan", default="grouping_and_splits/lidc_rebuilt/plan.csv")
ap.add_argument("--split-root", default="grouping_and_splits/splits_sgkf5")
ap.add_argument("--ext", default="lidc")
args = ap.parse_args()
LAB = {"Benign": 0, "Bengin": 0, "Malignant": 1, "Normal": 2}


def describe(path):
    a = np.asarray(Image.open(path).convert("L").resize((256, 256), Image.BILINEAR), np.float32)
    otsu = threshold_otsu(a)
    body = ndimage.binary_fill_holes(largest(a > otsu * 0.5 if otsu > 0 else a > 0))
    inner = ndimage.binary_erosion(body, iterations=4)
    vals = a[inner] if inner.any() else a[body]
    hi = np.percentile(a[body], 99)
    lung = inner & (a < otsu)
    dense = inner & (a > otsu + 0.6 * (hi - otsu))
    gx, gy = ndimage.sobel(a, 0), ndimage.sobel(a, 1)
    g = np.hypot(gx, gy)
    n = max(inner.sum(), 1)
    return dict(lung_frac=lung.sum() / n, dense_frac=dense.sum() / n, body_frac=body.mean(),
                mean_body=float(vals.mean()), edge=float(g[lung].mean()) if lung.any() else 0.0)


def threshold_otsu(a):
    h, e = np.histogram(a, 256, (0, 256))
    h = h.astype(float)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def largest(m):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    return lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)


def ens_ext(run):
    R = sum([json.load(open(f)) for f in sorted(glob.glob(f"{run}/split*.json"))], [])
    return np.mean([np.array(r["ext"][args.ext][args.readout]) for r in R], 0)


def ens_int(run, iq_ids):
    out = {}
    for f in sorted(glob.glob(f"{run}/split*.json")):
        R = json.load(open(f))
        k = Path(f).stem
        ids = pd.read_csv(f"{args.split_root}/{k}/test.csv")["image_id"].tolist()
        P = np.mean([np.array(r[args.readout]) for r in R], 0)
        out.update(dict(zip(ids, P)))
    return np.array([out[i] for i in iq_ids])


# descriptors
iq = pd.read_csv(args.iq_manifest)
li = pd.read_csv(args.lidc_manifest)
test_ids = sorted(set(sum([pd.read_csv(f)["image_id"].tolist() for f in glob.glob(f"{args.split_root}/split*/test.csv")], [])))
iq = iq[iq.image_id.isin(test_ids)].reset_index(drop=True)
D = []
for cohort, df, root in (("IQ", iq, args.iq_root), ("LIDC", li, args.lidc_root)):
    for _, r in df.iterrows():
        D.append(dict(cohort=cohort, image_id=r.image_id, y=LAB[r.label], **describe(Path(root) / r.image_path)))
D = pd.DataFrame(D)
plan = pd.read_csv(args.lidc_plan).rename(columns={"relative_path": "image_path"})
li = li.merge(plan[["image_path", "patient_id", "slice_index", "z_position", "slice_thickness"]], on="image_path", how="left")
D = D.merge(li[["image_id", "patient_id", "slice_index", "z_position", "slice_thickness"]], on="image_id", how="left")
desc = ["lung_frac", "dense_frac", "body_frac", "mean_body", "edge"]

# lesion scores
for run in args.runs:
    name = Path(run).name
    s = np.full(len(D), np.nan)
    Pl = ens_ext(run)
    s[(D.cohort == "LIDC").values] = (Pl[:, 0] + Pl[:, 1])[[li.image_id.tolist().index(i) for i in D.image_id[D.cohort == "LIDC"]]] \
        if len(Pl) == (D.cohort == "LIDC").sum() else np.nan
    Pi = ens_int(run, D.image_id[D.cohort == "IQ"].tolist())
    s[(D.cohort == "IQ").values] = Pi[:, 0] + Pi[:, 1]
    D["score_" + name] = s
scores = [c for c in D.columns if c.startswith("score_")]

print("# Normal-vs-lesion inversion diagnosis\n")
print("## Descriptor means by cohort and class (B / M / N)\n")
print("| descriptor | IQ B | IQ M | IQ N | LIDC B | LIDC M | LIDC N |\n|---|---|---|---|---|---|---|")
for d in desc + scores:
    row = [f"{D[(D.cohort == c) & (D.y == k)][d].mean():.3f}" for c in ("IQ", "LIDC") for k in (0, 1, 2)]
    print(f"| {d} | " + " | ".join(row) + " |")
print("\n## AUC of each descriptor for lesion (B+M) vs Normal, per cohort (>0.5: higher in lesion)\n")
print("| descriptor | IQ | LIDC | same direction |\n|---|---|---|---|")
for d in desc + scores:
    a = []
    for c in ("IQ", "LIDC"):
        m = D.cohort == c
        a.append(roc_auc_score((D.y[m] != 2).astype(int), D[d][m]))
    print(f"| {d} | {a[0]:.3f} | {a[1]:.3f} | {'yes' if (a[0] - .5) * (a[1] - .5) > 0 else 'no'} |")
print("\n## Spearman correlation with the lesion score, LIDC slices (all / within Normal / within lesion)\n")
L = D[D.cohort == "LIDC"]
print("| descriptor | " + " | ".join(scores) + " |\n|---|" + "---|" * len(scores))
for d in desc + ["z_position", "slice_thickness"]:
    cells = []
    for sc in scores:
        r_all = spearmanr(L[d], L[sc]).correlation
        r_n = spearmanr(L[L.y == 2][d], L[L.y == 2][sc]).correlation
        r_l = spearmanr(L[L.y != 2][d], L[L.y != 2][sc]).correlation
        cells.append(f"{r_all:+.2f} / {r_n:+.2f} / {r_l:+.2f}")
    print(f"| {d} | " + " | ".join(cells) + " |")
print("\n## LIDC Normal-vs-lesion AUC of the runs after matching on one descriptor\n")
print("Each Normal slice is paired with the lesion slice closest in the descriptor (without replacement). AUC on the matched set.\n")
print("| matched on | " + " | ".join(scores) + " | matched pairs |\n|---|" + "---|" * (len(scores) + 1))
for d in ["none"] + desc:
    if d == "none":
        M = L
    else:
        Nn = L[L.y == 2]
        Les = L[L.y != 2].copy()
        keep = []
        for _, r in Nn.sample(frac=1, random_state=0).iterrows():
            if Les.empty:
                break
            j = (Les[d] - r[d]).abs().idxmin()
            if abs(Les.at[j, d] - r[d]) <= 0.1 * L[d].std():
                keep += [r.name, j]
                Les = Les.drop(j)
        M = L.loc[keep]
    cells = [f"{roc_auc_score((M.y != 2).astype(int), M[sc]):.3f}" if M.y.nunique() > 1 and (M.y == 2).any() else "–" for sc in scores]
    print(f"| {d} | " + " | ".join(cells) + f" | {int((M.y == 2).sum())} |")
Path("outputs/analysis").mkdir(parents=True, exist_ok=True)
D.to_csv("outputs/analysis/diagnose_normal_inversion.csv", index=False)
print("\nPer-image descriptors and scores: outputs/analysis/diagnose_normal_inversion.csv")
