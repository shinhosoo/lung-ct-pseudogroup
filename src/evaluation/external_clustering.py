r"""External clustering validation: reconstructed pseudo-groups vs reference cases (LIDC-IDRI).

Reports ARI, NMI, AMI, V-measure, purity and pairwise F1, together with fragmentation (cases split over
several pseudo-groups) and contamination (pseudo-groups that mix cases). The reference case of an image is
given by the first --case-level folders of its path ("<class> cases/<case folder>/<slice>.png" -> 2).

    python src/evaluation/external_clustering.py --assignments outputs/partition/grouping/lidc/pseudo_group_assignments.csv \
        --output outputs/partition/grouping/lidc/external_clustering.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score, v_measure_score
from sklearn.metrics.cluster import contingency_matrix


def pairwise_scores(true, pred) -> dict:
    m = contingency_matrix(true, pred)
    both = sum(comb(int(n), 2) for n in m.ravel())
    in_pred = sum(comb(int(n), 2) for n in m.sum(axis=0))
    in_true = sum(comb(int(n), 2) for n in m.sum(axis=1))
    p = both / in_pred if in_pred else 1.0
    r = both / in_true if in_true else 1.0
    return {"pairwise_precision": p, "pairwise_recall": r, "pairwise_f1": 2 * p * r / (p + r) if p + r else 0.0}


def validate(true_cases, groups) -> dict:
    if len(true_cases) != len(groups):
        raise ValueError("Both labelings need one entry per image")
    groups_per_case = Counter(c for c, _ in set(zip(true_cases, groups)))
    sizes = Counter(groups)
    m = contingency_matrix(true_cases, groups)  # rows = cases, columns = groups
    majority = m.max(axis=0)
    contamination = 1.0 - majority / m.sum(axis=0)  # share of each group outside its majority case
    contaminated = contamination > 0
    return {
        "images": len(groups),
        "reference_cases": len(set(true_cases)),
        "pseudo_groups": len(sizes),
        "singleton_groups": sum(v == 1 for v in sizes.values()),
        "ari": float(adjusted_rand_score(true_cases, groups)),
        "nmi": float(normalized_mutual_info_score(true_cases, groups)),
        "ami": float(adjusted_mutual_info_score(true_cases, groups)),
        "v_measure": float(v_measure_score(true_cases, groups)),
        "purity": float(majority.sum() / m.sum()),
        **pairwise_scores(true_cases, groups),
        "fragmented_cases": int(sum(v > 1 for v in groups_per_case.values())),
        "mean_groups_per_case": float(np.mean(list(groups_per_case.values()))),
        "max_groups_per_case": int(max(groups_per_case.values())),
        "contaminated_groups": int(contaminated.sum()),
        "contaminated_images": int((m.sum(axis=0) - majority)[contaminated].sum()),
        "mean_cluster_contamination": float(contamination.mean()),
        "max_cluster_contamination": float(contamination.max()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--assignments", required=True, type=Path,
                   help="CSV with dataset_relative_path (or image_path) and pseudo_group_id.")
    p.add_argument("--case-level", type=int, default=2)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    with args.assignments.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    path_col = "dataset_relative_path" if "dataset_relative_path" in rows[0] else "image_path"
    cases = ["/".join(r[path_col].replace("\\", "/").split("/")[: args.case_level]) for r in rows]
    result = validate(cases, [r["pseudo_group_id"] for r in rows])
    for k, v in result.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
