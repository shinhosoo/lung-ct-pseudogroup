r"""Class-wise image properties of a LIDC-IDRI slice set.

For every class: number of images, non-square images, images in which more than 1% of the pixels are
darker than 20 (8-bit gray level), and the mean fraction of such pixels. All images are used.

    python scripts/lidc_image_stats.py --manifest grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --image-root data/LIDC-IDRI-rebuilt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True, type=Path)
ap.add_argument("--image-root", required=True, type=Path)
ap.add_argument("--thr", type=int, default=20)
args = ap.parse_args()

m = pd.read_csv(args.manifest)
rows = []
for _, r in m.iterrows():
    a = np.asarray(Image.open(args.image_root / r["image_path"]).convert("L"))
    dark = float((a < args.thr).mean())
    rows.append((r["label"], a.shape[0] != a.shape[1], dark > 0.01, dark, a.mean()))
d = pd.DataFrame(rows, columns=["label", "nonsquare", "dark1", "darkfrac", "mean_gray"])
print("| class | images | non-square | images with >1% dark | share | mean dark fraction | mean gray |")
print("|---|---|---|---|---|---|---|")
for lab, s in list(d.groupby("label")) + [("all", d)]:
    print(f"| {lab} | {len(s)} | {int(s.nonsquare.sum())} | {int(s.dark1.sum())} | {s.dark1.mean():.3f} | "
          f"{s.darkfrac.mean():.3f} | {s.mean_gray.mean():.1f} |")
