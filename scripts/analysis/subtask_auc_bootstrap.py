r"""Threshold-free external sub-task AUCs of several runs.

For every run (seed and fold ensemble of one read-out) the Normal-vs-lesion AUC, with the lesion score
P(Benign) + P(Malignant) over all slices, and the Benign-vs-Malignant AUC, with P(Malignant) / (P(Benign) +
P(Malignant)) over the lesion slices, are computed. Differences to --ref are tested with a paired bootstrap over
external cases.

    python scripts/analysis/subtask_auc_bootstrap.py --ref outputs/classification/proposed \
        outputs/classification/mil/clam_group outputs/classification/mil/dsmil_patch
"""
import argparse, glob, json
import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--ref", required=True)
ap.add_argument("--ext", default="lidc")
ap.add_argument("--readout", default="prob_bag")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()


def ens(d):
    R = sum([json.load(open(f)) for f in sorted(glob.glob(f"{d}/split*.json"))], [])
    e = R[0]["ext"][args.ext]
    return np.array(e["y"]), np.array(e["groups"]), np.mean([np.array(r["ext"][args.ext][args.readout]) for r in R], 0)


def aucs(y, P, idx):
    y, P = y[idx], P[idx]
    les = y != 2
    nl = roc_auc_score(les.astype(int), P[:, 0] + P[:, 1])
    bm = roc_auc_score((y[les] == 1).astype(int), P[les, 1] / (P[les, 0] + P[les, 1] + 1e-9))
    return nl, bm


y, g, Pr = ens(args.ref)
ug = np.unique(g)
cl = {u: np.where(g == u)[0] for u in ug}
rng = np.random.default_rng(0)
B = [np.concatenate([cl[u] for u in rng.choice(ug, len(ug))]) for _ in range(args.boot)]
B = [b for b in B if len(np.unique(y[b])) == 3]
base = np.arange(len(y))
r0 = aucs(y, Pr, base)
rb = np.array([aucs(y, Pr, b) for b in B])
print(f"reference {args.ref}: N/L AUC {r0[0]:.3f}, B/M AUC {r0[1]:.3f}  ({len(B)} bootstrap resamples, clusters = cases)\n")
print("| run | N/L AUC | B/M AUC | ref − run N/L [95% CI] | ref − run B/M [95% CI] |\n|---|---|---|---|---|")
for d in args.dirs:
    _, _, P = ens(d)
    a0 = aucs(y, P, base)
    ab = np.array([aucs(y, P, b) for b in B])
    dd = rb - ab
    ci = np.percentile(dd, [2.5, 97.5], axis=0)
    print(f"| {d} | {a0[0]:.3f} | {a0[1]:.3f} | {r0[0]-a0[0]:+.3f} [{ci[0,0]:+.3f}, {ci[1,0]:+.3f}] | {r0[1]-a0[1]:+.3f} [{ci[0,1]:+.3f}, {ci[1,1]:+.3f}] |")
