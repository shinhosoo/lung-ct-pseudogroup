"""Image-level five-fold partition with the folds of splits_sgkf5 replaced by image-level folds.

Every image is assigned to a test fold by StratifiedKFold over images (pseudo-groups ignored), so that the five test
folds together contain every image once, as in the group-disjoint five-fold partition. Within the remaining images,
1/8 is held out as validation (stratified). Rows and columns are taken from an existing split directory, so the
output can be used by every trainer. pseudo_group_id is kept and is used only for the group read-out.

    python src/grouping/make_image_kfold.py --source grouping_and_splits/splits_sgkf5/split1         --output-dir grouping_and_splits/splits_image5
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, type=Path, help="any split directory with train/val/test.csv")
ap.add_argument("--output-dir", required=True, type=Path)
ap.add_argument("--n-folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rows = pd.concat([pd.read_csv(args.source / f"{p}.csv") for p in ("train", "val", "test")], ignore_index=True)
rows = rows.drop_duplicates("image_id").sort_values("image_id").reset_index(drop=True)
y = rows["label_index"].to_numpy()
skf = StratifiedKFold(args.n_folds, shuffle=True, random_state=args.seed)
summary = {"method": "image-level StratifiedKFold (pseudo-groups ignored), inner validation 1/8",
           "seed": args.seed, "images": len(rows), "folds": []}
for k, (rest, test) in enumerate(skf.split(rows, y), start=1):
    train, val = train_test_split(rest, test_size=1 / 8, stratify=y[rest], random_state=args.seed)
    d = args.output_dir / f"split{k}"
    d.mkdir(parents=True, exist_ok=True)
    shared = 0
    for part, idx in (("train", train), ("val", val), ("test", test)):
        df = rows.iloc[sorted(idx)].copy()
        df["split"] = part
        df.to_csv(d / f"{part}.csv", index=False)
    shared = len(set(rows.pseudo_group_id.iloc[test]) & set(rows.pseudo_group_id.iloc[train]))
    summary["folds"].append({"split": k, "train": len(train), "val": len(val), "test": len(test),
                             "test_groups_also_in_train": shared})
(args.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
