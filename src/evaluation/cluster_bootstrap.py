r"""Case-level cluster bootstrap confidence intervals.

In each replicate, cases are sampled with replacement and all slices of a sampled case are included.
Metrics are computed at the slice level, and the 2.5th and 97.5th percentiles give the 95% interval.

Metrics: Accuracy, Macro-F1, Weighted-F1, Macro-Precision, Macro-Recall.
The case of a prediction is taken from its path (--case-level folders, LIDC-IDRI: 2) or from a case_id column.

    python src/evaluation/cluster_bootstrap.py --predictions outputs/external/lidc_predictions.csv \
        --output outputs/external/bootstrap.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

METRICS = ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall")


def _metrics(t, p, labels) -> dict:
    return {"accuracy": accuracy_score(t, p),
            "macro_f1": f1_score(t, p, labels=labels, average="macro", zero_division=0),
            "weighted_f1": f1_score(t, p, labels=labels, average="weighted", zero_division=0),
            "macro_precision": precision_score(t, p, labels=labels, average="macro", zero_division=0),
            "macro_recall": recall_score(t, p, labels=labels, average="macro", zero_division=0)}


def cluster_bootstrap(true, pred, cases, replicates: int = 2_000, seed: int = 0) -> dict:
    t, p, c = np.asarray(true), np.asarray(pred), np.asarray(cases)
    labels = sorted(set(t) | set(p))
    case_ids = sorted(set(c))
    members = [np.flatnonzero(c == k) for k in case_ids]
    point = _metrics(t, p, labels)
    rng = np.random.default_rng(seed)
    samples = {m: np.empty(replicates) for m in METRICS}
    for b in range(replicates):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for m, v in _metrics(t[idx], p[idx], labels).items():
            samples[m][b] = v
    return {"cases": len(case_ids), "images": len(t), "replicates": replicates, "seed": seed,
            "metrics": {m: {"point": float(point[m]), "low": float(np.percentile(samples[m], 2.5)),
                            "high": float(np.percentile(samples[m], 97.5))} for m in METRICS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", required=True, type=Path,
                    help="CSV with true_label, predicted_label and relative_path (or case_id).")
    ap.add_argument("--case-level", type=int, default=2)
    ap.add_argument("--replicates", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)
    with args.predictions.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if "case_id" in rows[0]:
        cases = [r["case_id"] for r in rows]
    else:
        cases = ["/".join(r["relative_path"].replace("\\", "/").split("/")[: args.case_level]) for r in rows]
    res = cluster_bootstrap([r["true_label"] for r in rows], [r["predicted_label"] for r in rows], cases,
                            args.replicates, args.seed)
    for m, v in res["metrics"].items():
        print(f"  {m:16s} {v['point']:.4f}  95% CI [{v['low']:.4f}, {v['high']:.4f}]")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
