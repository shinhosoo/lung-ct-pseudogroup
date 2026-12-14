"""Summary of the fixed 7:1:2 partition comparison (cross-split similarity and CNN baselines).

    python scripts/summarize_partition.py --similarity outputs/partition_matched/similarity/iq.json \
        --baselines outputs/partition_matched/baselines

Similarity: HSR, MaxSim (median, mean, p95, Cliff's delta) and Mutual-NN rates for the image-level and the
group-level test subsets, with their sizes. Baselines: accuracy, Macro-F1 and Weighted-F1 (%) as mean ± SD
over the seeds found in <baselines>/<partition>/<model>/s<seed>/test_metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--similarity", type=Path)
ap.add_argument("--baselines", type=Path)
args = ap.parse_args()

if args.similarity and args.similarity.exists():
    R = json.load(open(args.similarity))
    reps = R["representations"]
    lv = ("image_level", "group_level")
    first = next(iter(reps.values()))
    print(f"## Cross-split similarity (test images: image-level {first['image_level']['n_test']}, "
          f"group-level {first['group_level']['n_test']})\n")
    print("| representation | HSR image / group (%) | MaxSim median | mean | p95 | Cliff's delta |")
    print("|---|---|---|---|---|---|")
    for name, r in reps.items():
        a, b = r[lv[0]], r[lv[1]]
        print(f"| {name} | {100 * a['hsr']:.2f} / {100 * b['hsr']:.2f} | {a['median']:.3f} / {b['median']:.3f} | "
              f"{a['mean']:.3f} / {b['mean']:.3f} | {a['p95']:.3f} / {b['p95']:.3f} | {r['cliffs_delta']:.3f} |")
    if "dinov2_patch" in reps:
        r = reps["dinov2_patch"]
        print("\n| Mutual-NN (DINOv2) | image-level (%) | group-level (%) |\n|---|---|---|")
        for k in r[lv[0]]["mutual_nn"]:
            print(f"| {k} | {100 * r[lv[0]]['mutual_nn'][k]:.2f} | {100 * r[lv[1]]['mutual_nn'][k]:.2f} |")
    print()

if args.baselines and args.baselines.exists():
    print("## CNN baselines (%, mean ± SD over seeds)\n")
    parts = sorted(p.name for p in args.baselines.iterdir() if p.is_dir())
    models = sorted({m.name for p in parts for m in (args.baselines / p).iterdir() if m.is_dir()})
    keys = (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1"))
    print("| model | " + " | ".join(f"{lab} {p}" for _, lab in keys for p in parts) + " |")
    print("|---|" + "---|" * (len(keys) * len(parts)))
    for m in models:
        cells = []
        for k, _ in keys:
            for p in parts:
                vals = [json.load(open(f))[k] for f in sorted((args.baselines / p / m).glob("s*/test_metrics.json"))]
                cells.append(f"{100 * np.mean(vals):.2f} ± {100 * np.std(vals):.2f} (n={len(vals)})" if vals else "--")
        print(f"| {m} | " + " | ".join(cells) + " |")
