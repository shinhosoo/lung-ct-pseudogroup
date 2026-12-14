"""Export classification result files with image identifiers.

Result files written before image identifiers were stored in them (outputs/classification/<run>/split*.json)
keep the test predictions in the row order of <split-root>/split<k>/test.csv and the external predictions in
the row order of the external token file. This script attaches the image identifiers, checks that the stored
labels agree with the split files and the external manifest, and writes one CSV per run:

    run, split, seed, cohort, image_id, label, group, img_B, img_M, img_N, bag_B, bag_M, bag_N

    python scripts/export_predictions.py --split-root grouping_and_splits/splits_sgkf5 \
        --ext lidc=outputs/tokens/vits14/lidc.npz=grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --out results/predictions outputs/classification/proposed outputs/classification/frozen

Use the token file that the run was trained with (lidc.npz for the frozen-encoder models and MIL baselines,
lidc_d11.npz for the proposed model, lidc_raw.npz or lidc_d11_raw.npz for the runs without harmonization).
Result files that already contain test_image_ids and image_ids are exported with those identifiers.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

LAB = {"Bengin cases": 0, "Benign": 0, "Malignant cases": 1, "Malignant": 1, "Normal cases": 2, "Normal": 2}
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("runs", nargs="+", type=Path)
ap.add_argument("--split-root", required=True, type=Path)
ap.add_argument("--ext", action="append", default=[], help="NAME=TOKENS.npz=MANIFEST.csv")
ap.add_argument("--out", required=True, type=Path)
args = ap.parse_args()

EXT = {}
for spec in args.ext:
    name, tok, man = spec.split("=")
    ids = [str(i) for i in np.load(tok, allow_pickle=True)["image_id"]]
    m = pd.read_csv(man).set_index("image_id")
    EXT[name] = (ids, [LAB[m.label[i]] for i in ids])

args.out.mkdir(parents=True, exist_ok=True)
for run in args.runs:
    rows, problems = [], []
    for f in sorted(glob.glob(f"{run}/split*.json")):
        for r in json.load(open(f)):
            test = pd.read_csv(args.split_root / r["split"] / "test.csv")
            ids = r.get("test_image_ids") or [str(i) for i in test["image_id"]]
            if len(ids) != len(r["y"]) or list(test["label_index"].astype(int)) != list(r["y"]):
                problems.append(f"{f} seed {r['seed']}: test labels do not match {r['split']}/test.csv")
            for k, i in enumerate(ids):
                rows.append([run.name, r["split"], r["seed"], "internal", i, r["y"][k], r["groups"][k],
                             *r["prob_img"][k], *r["prob_bag"][k]])
            for name, e in r.get("ext", {}).items():
                if "image_ids" in e:
                    eids = e["image_ids"]
                elif name in EXT:
                    eids, elab = EXT[name]
                    if len(eids) != len(e["y"]) or list(elab) != list(e["y"]):
                        problems.append(f"{f} seed {r['seed']}: external labels do not match the token file of {name}")
                else:
                    problems.append(f"{f}: no image identifiers for external cohort {name} (use --ext)")
                    continue
                for k, i in enumerate(eids):
                    rows.append([run.name, r["split"], r["seed"], name, i, e["y"][k], e["groups"][k],
                                 *e["prob_img"][k], *e["prob_bag"][k]])
    out = args.out / f"{str(run).strip('/').replace('/', '__')}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "split", "seed", "cohort", "image_id", "label", "group",
                    "img_B", "img_M", "img_N", "bag_B", "bag_M", "bag_N"])
        w.writerows(rows)
    print(f"{run}: {len(rows)} rows -> {out}" + ("" if not problems else f"  ({len(problems)} problems)"))
    for p in problems:
        print("  " + p)
