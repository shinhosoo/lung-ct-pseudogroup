"""Plan the LIDC-IDRI external cohort (CPU, no CT download).

Protocol (every step is an option, defaults below):
  1. Scans: first scan per patient, slice thickness <= 2.5 mm                            --max-thickness
  2. Nodules: pylidc clusters of reader annotations (nodules >= 3 mm) annotated by at least
     3 radiologists                                                                     --min-readers
  3. Labels: median malignancy rating <= 2 -> Benign, >= 4 -> Malignant, otherwise excluded
     (alternatives: "all_side", "unanimous", "mean")                                    --label-rule
  4. Slices: consecutive range from the first to the last slice contoured by any reader, extended by
     2 slices on each side and clipped to the scan. Nodules whose extended range overlaps another
     nodule are excluded                                                                --margin
  5. Cases: at most one nodule per patient. 19 cases per class following a fixed profile of slices per
     case. The profile reproduces the per-case slice counts of the LIDC-IDRI cohort of an earlier version of
     the study (890 slices, 57 cases), whose selection was not documented. Targets are processed in descending order, and for each target the unused
     candidate with the closest slice count is taken (ties: ascending patient identifier).
  6. Normal: scans without any reader-annotated nodule >= 3 mm. The first 19 scans in patient-identifier
     order (--normal-order random for a seeded random choice). A block of consecutive slices centered on
     the middle slice with the length given by the profile.
  7. Conversion (build_lidc_cohort.py): Hounsfield units from rescale slope and intercept, window
     [-1350, 150] HU mapped to 0..255, 512 x 512 8-bit PNG.
With the defaults the cohort has 316 Benign, 279 Malignant and 293 Normal slices (888) from 57 cases.

Output: a plan CSV (one row per slice: class, case, patient, series UID, slice z position, ratings) and a
JSON summary. Requires pylidc and numpy.

    python src/lidc_cohort/plan_lidc_cohort.py --output outputs/lidc_cohort/plan.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

TARGET_PROFILE = {  # slices per case (cases 1..19), taken from the earlier cohort
    "Benign": [12, 15, 15, 16, 20, 9, 21, 20, 18, 22, 21, 19, 13, 11, 20, 14, 18, 16, 18],
    "Malignant": [11, 11, 22, 16, 18, 9, 20, 9, 10, 20, 18, 16, 10, 10, 12, 19, 17, 10, 21],
    "Normal": [14, 8, 9, 17, 11, 20, 21, 8, 11, 17, 20, 20, 22, 19, 20, 19, 13, 9, 15],
}


def _pylidc():
    for name, value in (("int", int), ("float", float), ("bool", bool)):  # pylidc 0.2.x uses removed aliases
        if not hasattr(np, name):
            setattr(np, name, value)
    try:  # pylidc imports pkg_resources, which recent setuptools no longer ships. It only needs resource_filename
        import pkg_resources  # noqa: F401
    except ImportError:
        import importlib.util
        import sys
        import types
        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = lambda pkg, name: str(Path(importlib.util.find_spec(pkg).origin).parent / name)
        sys.modules["pkg_resources"] = shim
    import pylidc as pl
    return pl


def label_of(scores, rule):
    if rule in ("median", "mean"):
        v = float(np.median(scores)) if rule == "median" else float(np.mean(scores))
        return "Benign" if v <= 2 else "Malignant" if v >= 4 else None
    if rule == "unanimous" and len(set(scores)) != 1:
        return None
    if max(scores) <= 2:
        return "Benign"
    if min(scores) >= 4:
        return "Malignant"
    return None


def collect(pl, args):
    scans = sorted(pl.query(pl.Scan).all(), key=lambda s: (s.patient_id, s.id))
    seen, nodules, normals = set(), {"Benign": [], "Malignant": []}, []
    for scan in scans:
        if scan.patient_id in seen:  # one scan per patient (the first by scan id)
            continue
        seen.add(scan.patient_id)
        if args.max_thickness and float(scan.slice_thickness) > args.max_thickness:
            continue
        zvals = [float(z) for z in scan.slice_zvals]
        if not scan.annotations:
            normals.append({"scan": scan, "zvals": zvals})
            continue
        clusters = scan.cluster_annotations(verbose=False)
        ranges = []
        for cl in clusters:
            ks = sorted({int(c.image_k_position) for a in cl for c in a.contours})
            ranges.append((ks[0], ks[-1], [int(a.malignancy) for a in cl]))
        for i, (lo, hi, scores) in enumerate(ranges):
            if len(scores) < args.min_readers:
                continue
            lab = label_of(scores, args.label_rule)
            if not lab:
                continue
            lo, hi = max(0, lo - args.margin), min(len(zvals) - 1, hi + args.margin)
            if any(not (h2 < lo or l2 > hi) for j, (l2, h2, _) in enumerate(ranges) if j != i):
                continue  # another nodule on one of these slices
            nodules[lab].append({"scan": scan, "zvals": zvals, "k": list(range(lo, hi + 1)), "scores": scores})
    return nodules, normals


def match_counts(cands, targets):
    used = set()
    order = sorted(range(len(targets)), key=lambda i: -targets[i])
    picks = {}
    for i in order:
        pool = [c for c in cands if c["scan"].patient_id not in used]
        if not pool:
            raise SystemExit("not enough candidates for this protocol")
        best = min(pool, key=lambda c: (abs(len(c["k"]) - targets[i]), c["scan"].patient_id))
        used.add(best["scan"].patient_id)
        picks[i] = best
    return [picks[i] for i in range(len(targets))]  # keep the order of the profile


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--max-thickness", type=float, default=2.5, help="0 = no limit")
    ap.add_argument("--min-readers", type=int, default=3)
    ap.add_argument("--label-rule", choices=["median", "all_side", "unanimous", "mean"], default="median")
    ap.add_argument("--margin", type=int, default=2, help="slices added before and after each nodule (0 = contours only)")
    ap.add_argument("--normal-order", choices=["patient_id", "random"], default="patient_id")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pl = _pylidc()
    nodules, normals = collect(pl, args)
    plan = {"Benign": match_counts(nodules["Benign"], TARGET_PROFILE["Benign"]),
            "Malignant": match_counts(nodules["Malignant"], TARGET_PROFILE["Malignant"])}
    pool = list(normals)
    if args.normal_order == "random":
        random.Random(args.seed).shuffle(pool)
    plan["Normal"] = []
    for n, item in zip(TARGET_PROFILE["Normal"], pool):
        mid = len(item["zvals"]) // 2
        start = max(0, mid - n // 2)
        plan["Normal"].append({**item, "k": list(range(start, start + n)), "scores": []})

    rows = []
    for cls, cases in plan.items():
        for case_no, c in enumerate(cases, start=1):
            scan = c["scan"]
            for slice_no, k in enumerate(c["k"], start=1):
                rows.append({
                    "class": cls, "case": case_no, "slice": slice_no,
                    "relative_path": f"{cls} cases/{cls} case ({case_no})/{cls} case ({slice_no}).png",
                    "patient_id": scan.patient_id, "series_instance_uid": scan.series_instance_uid,
                    "slice_index": k, "z_position": c["zvals"][k],
                    "slice_thickness": float(scan.slice_thickness), "malignancy_ratings": " ".join(map(str, c["scores"])),
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    per_class = Counter(r["class"] for r in rows)
    summary = {
        "protocol": {k: v for k, v in vars(args).items() if k != "output"},
        "candidates": {"Benign": len(nodules["Benign"]), "Malignant": len(nodules["Malignant"]), "Normal": len(normals)},
        "cases": {c: len(v) for c, v in plan.items()}, "patients": len({r["patient_id"] for r in rows}),
        "slices": dict(per_class), "slices_total": len(rows),
        "target_slices": {c: sum(v) for c, v in TARGET_PROFILE.items()},
        "slice_count_per_case": {c: [len(x["k"]) for x in v] for c, v in plan.items()},
        "series_to_download": len({r["series_instance_uid"] for r in rows}),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("candidates", "cases", "patients", "slices", "slices_total", "target_slices")}, indent=1))
    print(f"Wrote {args.output} ({len(rows)} slices from {summary['series_to_download']} series)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
