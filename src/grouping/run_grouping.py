r"""Run pseudo-group reconstruction (stages 3-7) and save the group assignments.

Calls the reconstruction functions in order, with the default ReconstructionConfig:

    prepare_similarity            (similarity.py)
    construct_strict_seed_groups  (strict_seeds.py)
    expand_singletons             (singleton_expansion.py)
    compute_adaptive_edges        (adaptive_edges.py)
    build_candidate_bridges       (group_refinement.py)
    conservative_group_refinement (group_refinement.py)

The script only passes each function's return values to the next function. It does
not change any threshold or rule.

Input: the output folder of run_extraction.py (patch_layer_8.npz + image_index.csv).

Output:
  --output       CSV in the format of grouping_and_splits/pseudo_group_assignments.csv
                 (image_id, dataset_relative_path, pseudo_group_id)
  --summary      JSON with per-stage counts and the calibrated thresholds (optional)

Group numbering: groups are numbered in the order conservative_group_refinement
returns them (larger groups first, equal sizes ordered by their smallest image_id).
Rows are written group by group, image_ids ascending within a group.

Example (run from the repository root):

    python src/grouping/run_grouping.py \
        --features-dir features/iq \
        --output outputs/grouping/pseudo_group_assignments.csv \
        --summary outputs/grouping/summary.json

Runtime and memory: the similarity stage compares every image pair in pure Python.
For 1,097 images this takes roughly 1.5-2 h on one CPU core. Peak RAM is about
6.5 GB by default and about 4.5 GB with --mmap.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adaptive_edges import compute_adaptive_edges  # noqa: E402
from group_refinement import (  # noqa: E402
    build_candidate_bridges,
    conservative_group_refinement,
)
from similarity import ReconstructionConfig, prepare_similarity  # noqa: E402
from singleton_expansion import expand_singletons  # noqa: E402
from strict_seeds import construct_strict_seed_groups  # noqa: E402


def load_features(features_dir: Path, layer: int = 8, mmap: bool = False):
    """Read the files written by extraction.extract_features.

    mmap=True stores the feature array once as an uncompressed .npy file next to the
    .npz and memory-maps it, so the array is read from disk instead of being held in
    RAM. The values passed to the grouping functions are identical.
    """
    npz_path = features_dir / f"patch_layer_{layer}.npz"
    index_path = features_dir / "image_index.csv"
    with np.load(npz_path) as data:
        metadata = json.loads(str(data["metadata"])) if "metadata" in data else {}
        if not mmap:
            features = data["features"]
        else:
            npy_path = features_dir / f"patch_layer_{layer}.features.npy"
            if not npy_path.exists() or npy_path.stat().st_mtime < npz_path.stat().st_mtime:
                np.save(npy_path, data["features"])
    if mmap:
        features = np.load(npy_path, mmap_mode="r")
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row["image_index"]))
    if [int(row["image_index"]) for row in rows] != list(range(len(features))):
        raise ValueError(f"{index_path} does not match the rows of {npz_path}.")
    image_ids = [row["image_id"] for row in rows]
    paths = {row["image_id"]: row["image_path"] for row in rows}
    return features, image_ids, paths, metadata


def reconstruct(features, image_ids, config: ReconstructionConfig, log=print, bridge_quantiles=None):
    """Run stages 3-7. Returns (final_groups, summary).

    bridge_quantiles: optional list of values for config.bridge_threshold_quantile. Stages 3-6
    do not use that value, so they run once. Stage 7 (candidate bridges + refinement) is
    repeated for each quantile. The results are returned in summary["sensitivity"].
    """
    summary: dict = {}

    def step(name, fn):
        start = time.time()
        log(f"[{time.strftime('%H:%M:%S')}] {name} ...")
        result = fn()
        summary.setdefault("seconds", {})[name] = round(time.time() - start, 1)
        return result

    pairs, neighbors = step(
        "similarity", lambda: prepare_similarity(features, image_ids, config))

    seed_groups, ranks = step(
        "strict_seeds",
        lambda: construct_strict_seed_groups(image_ids, neighbors, pairs, config))
    summary["strict_seed_groups"] = len(seed_groups)
    summary["strict_seed_non_singleton"] = sum(len(g) > 1 for g in seed_groups)

    groups, remaining_singletons, accepted = step(
        "singleton_expansion",
        lambda: expand_singletons(seed_groups, image_ids, pairs, config))
    summary["expanded_singletons"] = len(accepted)
    summary["groups_after_expansion"] = len(groups)
    summary["remaining_singletons"] = len(remaining_singletons)

    eligible_edges, calibration = step(
        "adaptive_edges",
        lambda: compute_adaptive_edges(
            image_ids, neighbors, ranks, pairs, remaining_singletons, config))
    summary["eligible_edges"] = len(eligible_edges)
    summary["edge_types"] = {
        kind: sum(edge["edge_type"] == kind for edge in eligible_edges)
        for kind in sorted({edge["edge_type"] for edge in eligible_edges})
    }
    summary["adaptive_calibration"] = calibration

    original_groups, bridges, theta_m, theta_a = step(
        "candidate_bridges",
        lambda: build_candidate_bridges(groups, eligible_edges, config))
    summary["candidate_bridges"] = len(bridges)
    summary["theta_m"] = theta_m
    summary["theta_a"] = theta_a

    final_groups, accepted_merges = step(
        "refinement",
        lambda: conservative_group_refinement(
            original_groups, bridges, eligible_edges, theta_m, theta_a, config))
    sizes = [len(group) for group in final_groups]
    summary["accepted_merges"] = accepted_merges
    summary["final_groups"] = len(final_groups)
    summary["final_singletons"] = sizes.count(1)
    summary["largest_group"] = max(sizes)
    summary["images"] = sum(sizes)

    if sorted(image for group in final_groups for image in group) != sorted(image_ids):
        raise RuntimeError("Final groups do not cover every image exactly once.")

    if bridge_quantiles:
        summary["sensitivity"] = {}
        for q in bridge_quantiles:
            cfg_q = replace(config, bridge_threshold_quantile=float(q))
            orig_q, bridges_q, tm_q, ta_q = build_candidate_bridges(groups, eligible_edges, cfg_q)
            final_q, merges_q = conservative_group_refinement(orig_q, bridges_q, eligible_edges, tm_q, ta_q, cfg_q)
            sizes_q = [len(g) for g in final_q]
            summary["sensitivity"][str(q)] = {
                "theta_m": tm_q, "theta_a": ta_q, "candidate_bridges": len(bridges_q),
                "accepted_merges": merges_q, "merges_including_expansion": merges_q + len(accepted),
                "final_groups": len(final_q), "final_singletons": sizes_q.count(1), "largest_group": max(sizes_q),
                "groups": final_q,
            }
            fmt = lambda v: "none (no candidate bridges)" if v is None else f"{v:.6f}"
            log(f"  bridge quantile {q}: theta_m {fmt(tm_q)} theta_a {fmt(ta_q)} merges {merges_q} "
                f"groups {len(final_q)} singletons {sizes_q.count(1)} largest {max(sizes_q)}")
    summary["strict_seed_largest_group"] = max(len(g) for g in seed_groups)
    summary["merges_including_expansion"] = accepted_merges + len(accepted)
    return final_groups, summary


def write_assignments(path: Path, final_groups, paths, prefix: str, digits: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "dataset_relative_path", "pseudo_group_id"])
        for number, group in enumerate(final_groups, start=1):
            group_id = f"{prefix}{number:0{digits}d}"
            for image_id in sorted(group):
                writer.writerow([image_id, paths[image_id], group_id])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-dir", required=True, type=Path,
                        help="Folder with patch_layer_8.npz and image_index.csv.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Assignment CSV to write.")
    parser.add_argument("--summary", type=Path, default=None,
                        help="Optional JSON with per-stage counts and thresholds.")
    parser.add_argument("--layer", type=int, default=8, help="0-based block index (8 = ninth block)")
    parser.add_argument("--mmap", action="store_true",
                        help="Read the feature array from disk (memory-mapped) to lower "
                             "peak RAM by about the size of the array (2.3 GB for 1,097 images).")
    parser.add_argument("--bridge-quantiles", type=float, nargs="+", default=None,
                        help="Sensitivity analysis: also run stage 7 with these bridge-threshold quantiles "
                             "(e.g. 2.5 5 10). Stages 3-6 run once. One extra assignment CSV per value.")
    parser.add_argument("--group-prefix", default="local_final_group_")
    parser.add_argument("--digits", type=int, default=4)
    args = parser.parse_args(argv)

    features, image_ids, paths, metadata = load_features(args.features_dir, args.layer, args.mmap)
    print(f"{len(image_ids)} images, features {tuple(features.shape)}, "
          f"model {metadata.get('model', 'unknown')}")

    config = ReconstructionConfig()
    final_groups, summary = reconstruct(features, image_ids, config, bridge_quantiles=args.bridge_quantiles)

    write_assignments(args.output, final_groups, paths, args.group_prefix, args.digits)
    for q, res in (summary.get("sensitivity") or {}).items():
        out_q = args.output.with_name(f"{args.output.stem}_bridge_q{q}{args.output.suffix}")
        write_assignments(out_q, res.pop("groups"), paths, args.group_prefix, args.digits)
        print(f"Wrote {out_q}")
    print(f"Wrote {args.output}: {summary['final_groups']} groups, "
          f"{summary['final_singletons']} singletons, largest {summary['largest_group']}")

    if args.summary:
        summary["config"] = asdict(config)
        summary["feature_metadata"] = metadata
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
