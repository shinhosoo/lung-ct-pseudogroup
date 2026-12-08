r"""External AUCs within slice-thickness strata.

In the LIDC-IDRI cohort, none of the Benign cases has 2.5 mm slices, whereas most Malignant and Normal cases do.
The slices are therefore split into thin (at most 1.25 mm) and thick (2.5 mm) strata, and the Normal-vs-lesion,
Malignant-vs-Normal and Benign-vs-Malignant AUCs of every run (seed and fold ensemble) are reported per stratum.

    python scripts/analysis/thickness_stratified_eval.py outputs/classification/proposed \
        outputs/classification/mil/clam_group
"""
import argparse, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--ext", default="lidc")
ap.add_argument("--readout", default="prob_bag")
ap.add_argument("--manifest", default="grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv")
ap.add_argument("--plan", default="grouping_and_splits/lidc_rebuilt/plan.csv")
args = ap.parse_args()
m = pd.read_csv(args.manifest).merge(pd.read_csv(args.plan).rename(columns={"relative_path": "image_path"})
                                     [["image_path", "slice_thickness", "patient_id"]], on="image_path", how="left")
th = m.slice_thickness.values
strata = {"all": np.ones(len(m), bool), "thin <=1.25 mm": th <= 1.25, "thick 2.5 mm": th == 2.5}


def auc(y, s):
    return f"{roc_auc_score(y, s):.3f}" if 0 < y.sum() < len(y) else "–"


first = True
for d in args.dirs:
    R = sum([json.load(open(f)) for f in sorted(glob.glob(f"{d}/split*.json"))], [])
    y = np.array(R[0]["ext"][args.ext]["y"])
    P = np.mean([np.array(r["ext"][args.ext][args.readout]) for r in R], 0)
    if first:
        print("Slices (cases) per stratum, B / M / N:")
        for k, s in strata.items():
            n = [f"{(s & (y == c)).sum()} ({m[s & (y == c)].patient_id.nunique()})" for c in range(3)]
            print(f"  {k}: " + " / ".join(n))
        print("\n| run | stratum | N/L AUC | M/N AUC | B/M AUC |\n|---|---|---|---|---|")
        first = False
    for k, s in strata.items():
        yy, PP = y[s], P[s]
        les = yy != 2
        mn = yy != 0
        print(f"| {d} | {k} | {auc(les.astype(int), PP[:, 0] + PP[:, 1])} | {auc((yy[mn] == 1).astype(int), PP[mn, 1])} | "
              f"{auc((yy[les] == 1).astype(int), PP[les, 1] / (PP[les, 0] + PP[les, 1] + 1e-9))} |")
