"""Summary of classification runs (internal folds and external LIDC-IDRI cohort).

For every run directory (five split*.json files) and read-out (img, img+gmean, gmean, bag):
internal per-seed mean / pooled Macro-F1, pooled recall B/M/N, external mean ± SD over trained instances,
seed/fold-ensemble Macro-F1, ensemble predicted class counts, and the two-level analysis
(Normal-vs-lesion AUC, lesion sensitivity / specificity, Benign-vs-Malignant AUC, mean over instances).
Paired cluster-bootstrap differences (pseudo-groups internally, cases externally) against --ref.

    python scripts/summarize_classification.py --ext lidc --ref outputs/classification/proposed:bag DIR [DIR ...]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", type=Path)
ap.add_argument("--ext", default="lidc")
ap.add_argument("--ref", default="", help="DIR:READOUT used as reference for bootstrap differences")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
mf = lambda y, p: f1_score(y, p.argmax(1), average="macro")


def gmean(P, g):
    out = np.empty_like(P)
    for u in np.unique(g):
        m = g == u
        out[m] = P[m].mean(0)
    return out


READ = {"img": lambda I, B, g: I, "img+gmean": lambda I, B, g: .5 * I + .5 * gmean(I, g),
        "gmean": lambda I, B, g: gmean(I, g), "bag": lambda I, B, g: B}


def load(d):
    R = sum([json.load(open(f)) for f in sorted(glob.glob(f"{d}/split*.json"))], [])
    return R if len({r["split"] for r in R}) == 5 else None


def internal(R, rd):
    per, Y, P, G = [], [], [], []
    for s in sorted({r["split"] for r in R}):
        rs = [r for r in R if r["split"] == s]
        y, g = np.array(rs[0]["y"]), np.array(rs[0]["groups"])
        ps = [READ[rd](np.array(r["prob_img"]), np.array(r["prob_bag"]), g) for r in rs]
        per += [mf(y, p) for p in ps]
        Y.append(y)
        P.append(np.mean(ps, 0))
        G.append(g)
    return np.mean(per), np.concatenate(Y), np.concatenate(P), np.concatenate(G)


def two(y, P):
    les = (y != 2).astype(int)
    pl = (P.argmax(1) != 2).astype(int)
    m = les == 1
    return (roc_auc_score(les, P[:, 0] + P[:, 1]), pl[les == 1].mean(), 1 - pl[les == 0].mean(),
            roc_auc_score((y[m] == 1).astype(int), P[m, 1] / (P[m, 0] + P[m, 1] + 1e-9)))


def external(R, rd):
    e0 = R[0]["ext"][args.ext]
    y, g = np.array(e0["y"]), np.array(e0["groups"])
    ps = [READ[rd](np.array(r["ext"][args.ext]["prob_img"]), np.array(r["ext"][args.ext]["prob_bag"]), g) for r in R]
    f = [mf(y, p) for p in ps]
    return np.mean(f), np.std(f), np.mean([two(y, p) for p in ps], 0), y, np.mean(ps, 0), g


def boot(y, pa, pb, g, n):
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        d.append(mf(y[s], pa[s]) - mf(y[s], pb[s]))
    return mf(y, pa) - mf(y, pb), np.percentile(d, [2.5, 97.5])


runs = {str(d): load(d) for d in args.dirs}
runs = {k: v for k, v in runs.items() if v and args.ext in v[0]["ext"]}
print(f"external slice set: {args.ext}\n")
print("| run | read-out | internal mean / pooled | recall B/M/N | ext mean ± SD | ext ensemble | ens. predicted B/M/N | N/L AUC | sens / spec | B/M AUC |")
print("|---|---|---|---|---|---|---|---|---|---|")
for k, R in runs.items():
    for rd in READ:
        m, y, p, _ = internal(R, rd)
        rec = recall_score(y, p.argmax(1), average=None)
        f, s, t, ye, pe, _ = external(R, rd)
        cnt = np.bincount(pe.argmax(1), minlength=3)
        print(f"| {k} | {rd} | {m:.3f} / {mf(y, p):.3f} | {rec[0]:.3f}/{rec[1]:.3f}/{rec[2]:.3f} | {f:.3f} ± {s:.3f} | "
              f"{mf(ye, pe):.3f} | {cnt[0]}/{cnt[1]}/{cnt[2]} | {t[0]:.3f} | {t[1]:.2f} / {t[2]:.2f} | {t[3]:.3f} |")
if args.ref:
    rdir, rrd = args.ref.rsplit(":", 1)
    Rr = load(Path(rdir))
    _, y, pr, g = internal(Rr, rrd)
    _, _, _, ye, per_, ge = external(Rr, rrd)
    print(f"\nPaired cluster bootstrap ({args.boot}), reference {args.ref} minus run:")
    for k, R in runs.items():
        for rd in ("img", "img+gmean", "bag"):
            _, _, pa, _ = internal(R, rd)
            d, ci = boot(y, pr, pa, g, args.boot)
            _, _, _, _, pe, _ = external(R, rd)
            d2, ci2 = boot(ye, per_, pe, ge, args.boot)
            print(f"- vs {k}:{rd}: internal {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], {args.ext} {d2:+.3f} [{ci2[0]:+.3f}, {ci2[1]:+.3f}]")
