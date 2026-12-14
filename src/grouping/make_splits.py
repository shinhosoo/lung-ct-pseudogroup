r"""Group-disjoint train/val/test splits with stratified group k-fold.

Partitioning with scikit-learn's StratifiedGroupKFold:

  * pseudo-groups are indivisible: every image of a group lands in the same subset.
  * the class distribution of each subset follows the whole dataset as closely as
    the group sizes allow (stratification on the image labels).
  * target ratio train/val/test 7:1:2. The data are cut into 5 folds (20 % each).
    The remaining 80 % is cut into 8 folds and one of them (10 % of all) is val.
  * the test sets of the produced splits never overlap (split k uses fold k as test).

The 7:1:2 splits in grouping_and_splits/splits_released were made separately: they exclude the one
mixed-class pseudo-group, and their three test sets overlap. The five-fold partition used for classification
(grouping_and_splits/splits_sgkf5) was made with this script:
    --n-folds 5 --test-folds 1 2 3 4 5 --seed 0

Input: an assignment CSV with image_id, dataset_relative_path, pseudo_group_id
(grouping_and_splits/pseudo_group_assignments.csv or the output of run_grouping.py).
The class is the top-level folder of dataset_relative_path.

Output (--output-dir): split1/ ... splitN/ each with train.csv, val.csv, test.csv in
the column format of splits_released
(split, pseudo_group_id, image_id, relative_path, filename, label, label_index),
plus split_summary.json with sizes, class counts and the checks that were run.

Other partitions (same output format):
  --level image              image-level partition (the conventional baseline): images are
                             assigned independently, stratified by class, 7:1:2. One split per
                             seed in --image-seeds. Pseudo-groups are ignored.
  --group-from-path-level K  use the K-th folder of the relative path as the group instead of
                             pseudo_group_id (LIDC-IDRI: K = 2 gives the reference case, i.e. the
                             case-disjoint partition).

Example (run from the repository root, needs scikit-learn):

    python src/grouping/make_splits.py --assignments grouping_and_splits/pseudo_group_assignments.csv \
        --output-dir grouping_and_splits/splits_sgkf5 --n-folds 5 --test-folds 1 2 3 4 5 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

CLASS_FOLDERS = ("Bengin cases", "Malignant cases", "Normal cases")  # label_index 0, 1, 2
ALIASES = {"benign cases": "Bengin cases", "bengin cases": "Bengin cases",
           "malignant cases": "Malignant cases", "normal cases": "Normal cases"}
COLUMNS = ["split", "pseudo_group_id", "image_id", "relative_path", "filename", "label", "label_index"]


def read_assignments(path: Path, group_from_path_level: int = 0):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"image_id", "dataset_relative_path", "pseudo_group_id"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{path}: needs columns {sorted(need)}")
    out = []
    for row in rows:
        rel = row["dataset_relative_path"].replace("\\", "/")
        folder = ALIASES.get(rel.split("/")[0].strip().lower())
        if folder is None:
            raise ValueError(f"Unknown class folder in {rel!r}")
        group = row["pseudo_group_id"]
        if group_from_path_level:
            parts = rel.split("/")
            if len(parts) <= group_from_path_level:
                raise ValueError(f"{rel!r} has no folder at level {group_from_path_level}")
            group = "/".join(parts[:group_from_path_level])
        out.append({"image_id": row["image_id"], "relative_path": rel, "pseudo_group_id": group,
                    "filename": rel.split("/")[-1], "label": folder, "label_index": CLASS_FOLDERS.index(folder)})
    ids = [r["image_id"] for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate image_id values")
    return out


def make_splits(rows, n_folds=5, test_folds=(1, 2, 3), val_folds=8, seed=0, exclude_mixed=False):
    from sklearn.model_selection import StratifiedGroupKFold

    classes_per_group: dict[str, set] = {}
    for r in rows:
        classes_per_group.setdefault(r["pseudo_group_id"], set()).add(r["label"])
    mixed = sorted(g for g, c in classes_per_group.items() if len(c) > 1)
    if exclude_mixed:
        rows = [r for r in rows if r["pseudo_group_id"] not in set(mixed)]

    y = np.array([r["label_index"] for r in rows])
    groups = np.array([r["pseudo_group_id"] for r in rows])
    X = np.zeros(len(rows))
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in outer.split(X, y, groups)]

    splits = []
    for k in test_folds:
        if not 1 <= k <= n_folds:
            raise ValueError(f"test fold {k} outside 1..{n_folds}")
        test_idx = folds[k - 1]
        rest = np.setdiff1d(np.arange(len(rows)), test_idx)
        inner = StratifiedGroupKFold(n_splits=val_folds, shuffle=True, random_state=seed)
        train_pos, val_pos = next(inner.split(X[rest], y[rest], groups[rest]))
        parts = {"train": rest[train_pos], "val": rest[val_pos], "test": test_idx}
        splits.append({p: [rows[i] for i in sorted(idx, key=lambda i: (rows[i]["label_index"], rows[i]["pseudo_group_id"], rows[i]["image_id"]))]
                       for p, idx in parts.items()})
    return splits, mixed, len(rows)


def make_image_level_splits(rows, seeds=(0,), test_size=0.2, val_size=0.1):
    """Image-level 7:1:2 partition, stratified by class. Pseudo-groups are ignored."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(rows))
    y = np.array([r["label_index"] for r in rows])
    splits = []
    for seed in seeds:
        rest, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
        train, val = train_test_split(rest, test_size=val_size / (1 - test_size), stratify=y[rest], random_state=seed)
        parts = {"train": train, "val": val, "test": test}
        splits.append({p: [rows[i] for i in sorted(v, key=lambda i: (rows[i]["label_index"], rows[i]["image_id"]))]
                       for p, v in parts.items()})
    return splits


def check(splits, n_images, level="group"):
    report = {"group_disjoint": True, "covers_all_images": True, "test_overlap": {}}
    for k, sp in enumerate(splits, start=1):
        owner = {}
        for part, rows in sp.items():
            for r in rows:
                if owner.setdefault(r["pseudo_group_id"], part) != part:
                    report["group_disjoint"] = False
        report["level"] = level
        if sum(len(v) for v in sp.values()) != n_images:
            report["covers_all_images"] = False
    tests = [{r["image_id"] for r in sp["test"]} for sp in splits]
    for a in range(len(tests)):
        for b in range(a + 1, len(tests)):
            report["test_overlap"][f"split{a+1}-split{b+1}"] = len(tests[a] & tests[b])
    return report


def describe(rows):
    c = Counter(r["label"] for r in rows)
    return {"images": len(rows), "groups": len({r["pseudo_group_id"] for r in rows}),
            "class_counts": {name: c.get(name, 0) for name in CLASS_FOLDERS}}


def write(splits, out_dir: Path):
    for k, sp in enumerate(splits, start=1):
        d = out_dir / f"split{k}"
        d.mkdir(parents=True, exist_ok=True)
        for part, rows in sp.items():
            with (d / f"{part}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                w.writeheader()
                for r in rows:
                    w.writerow({"split": part, **{c: r[c] for c in COLUMNS if c != "split"}})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-folds", type=int, default=5, help="Outer folds. Test = 1/n of the data (default 5 -> 20 %%).")
    parser.add_argument("--test-folds", type=int, nargs="+", default=[1, 2, 3],
                        help="Which outer folds become split1, split2, ... (default 1 2 3).")
    parser.add_argument("--val-folds", type=int, default=8,
                        help="Inner folds on the remaining data. One becomes val (default 8 -> 10 %% of all).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--level", choices=["group", "image"], default="group")
    parser.add_argument("--image-seeds", type=int, nargs="+", default=[0],
                        help="--level image: one split per seed (default: 0).")
    parser.add_argument("--group-from-path-level", type=int, default=0,
                        help="Use the first K folders of the relative path as the group (LIDC case: 2).")
    parser.add_argument("--exclude-mixed", action="store_true",
                        help="Drop pseudo-groups that contain more than one class (as in splits_released). "
                             "With --level image, the images of these groups are dropped before the split.")
    args = parser.parse_args(argv)

    import sklearn

    rows = read_assignments(args.assignments, args.group_from_path_level)
    if args.level == "image":
        mixed = []
        if args.exclude_mixed:                       # same image set as the group-disjoint splits_released
            classes = {}
            for r in rows:
                classes.setdefault(r["pseudo_group_id"], set()).add(r["label_index"])
            mixed = sorted(g for g, c in classes.items() if len(c) > 1)
            rows = [r for r in rows if r["pseudo_group_id"] not in set(mixed)]
        splits, n_used = make_image_level_splits(rows, args.image_seeds), len(rows)
        report = check(splits, n_used, "image")
        if not report["covers_all_images"]:
            raise RuntimeError(f"Split checks failed: {report}")
    else:
        splits, mixed, n_used = make_splits(rows, args.n_folds, tuple(args.test_folds), args.val_folds,
                                            args.seed, args.exclude_mixed)
        report = check(splits, n_used)
        if not report["group_disjoint"] or not report["covers_all_images"]:
            raise RuntimeError(f"Split checks failed: {report}")
    write(splits, args.output_dir)

    summary = {
        "method": ("sklearn train_test_split, stratified by class (image-level)" if args.level == "image"
                   else "sklearn StratifiedGroupKFold (outer test folds, inner validation fold)"),
        "level": args.level, "image_seeds": args.image_seeds if args.level == "image" else None,
        "group_from_path_level": args.group_from_path_level,
        "sklearn_version": sklearn.__version__,
        "assignments": str(args.assignments),
        "seed": args.seed, "n_folds": args.n_folds, "test_folds": args.test_folds, "val_folds": args.val_folds,
        "mixed_class_groups": mixed, "mixed_class_groups_excluded": args.exclude_mixed,
        "images_used": n_used, "whole_dataset": describe(rows),
        "checks": report,
        "splits": {f"split{k}": {p: describe(v) for p, v in sp.items()} for k, sp in enumerate(splits, start=1)},
    }
    (args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{n_used} images, {len({r['pseudo_group_id'] for r in rows})} groups, mixed-class groups: {mixed or 'none'}"
          f"{' (excluded)' if args.exclude_mixed and mixed else ''}")
    for name, sp in summary["splits"].items():
        print(f"  {name}: " + "  ".join(f"{p} {d['images']:4d} ({'/'.join(str(v) for v in d['class_counts'].values())})"
                                       for p, d in sp.items()))
    print(f"  level: {args.level}   group-disjoint: {report['group_disjoint']}   test overlap: {report['test_overlap']}")
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
