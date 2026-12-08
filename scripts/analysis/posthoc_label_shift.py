r"""Class-prior correction of external predictions, applied in the same way to every run.

LIDC-IDRI has about one third of the slices in each class, whereas about half of the IQ-OTH/NCCD images are
Malignant. Under a pure change of class priors, p_t(y|x) is proportional to p_s(y|x) pi_t(y) / pi_s(y). For every
trained instance and read-out, pi_s is the mean predicted probability on its internal test fold, and pi_t is

  --method em        estimated from the unlabeled external predictions by EM (Saerens et al., 2002)
  --method uniform   one third per class

Internal predictions are copied unchanged. The corrected runs are written to <out-root>/<run>_<method>/ in the
input format, so that scripts/summarize_classification.py can be applied to them.

    python scripts/analysis/posthoc_label_shift.py --ext lidc --method uniform \
        --out-root outputs/analysis/labelshift outputs/classification/proposed
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("--ext", default="lidc")
ap.add_argument("--method", default="em", choices=["em", "uniform"])
ap.add_argument("--out-root", type=Path, default=Path("outputs/analysis/labelshift"))
args = ap.parse_args()


def em_prior(P, pi_s, iters=1000, tol=1e-8):
    pi = pi_s.copy()
    for _ in range(iters):
        Q = P * (pi / pi_s)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    return pi


def adjust(P, pi_s):
    pi_s = np.clip(pi_s, 1e-6, None)
    pi_s = pi_s / pi_s.sum()
    pi_t = em_prior(P, pi_s) if args.method == "em" else np.full(P.shape[1], 1.0 / P.shape[1])
    Q = P * (pi_t / pi_s)
    return Q / Q.sum(1, keepdims=True), pi_t


for d in args.dirs:
    files = sorted(glob.glob(f"{d}/split*.json"))
    if len(files) != 5:
        print(f"skip {d}: {len(files)} split files")
        continue
    name = "_".join(Path(d).parts[-3:]).replace("outputs_", "") + "_" + args.method
    out = args.out_root / name
    out.mkdir(parents=True, exist_ok=True)
    priors = []
    for f in files:
        R = json.load(open(f))
        for r in R:
            if args.ext not in r.get("ext", {}):
                continue
            e = r["ext"][args.ext]
            for key in ("prob_img", "prob_bag"):
                Q, pi_t = adjust(np.array(e[key]), np.array(r[key]).mean(0))
                e[key] = Q.tolist()
                if key == "prob_bag":
                    priors.append(pi_t)
        json.dump(R, open(out / Path(f).name, "w"))
    print(f"{d} -> {out}  mean estimated external prior B/M/N (bag read-out): {np.round(np.mean(priors, 0), 3)}")
