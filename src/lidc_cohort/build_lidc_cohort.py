r"""Download the planned LIDC-IDRI series and write the cohort as PNG files (run on a machine with internet).

Input: the plan CSV from plan_lidc_cohort.py. Only the planned series are downloaded (57 series,
roughly 5-10 GB) from the NCI Imaging Data Commons with idc-index (public, no login).

Conversion:
  HU = stored value * RescaleSlope + RescaleIntercept
  window [-1350, 150] HU (lung window W1500 / L-600) -> 0..255, clipped
  512 x 512 8-bit grayscale PNG (images of another size are resized with bilinear interpolation)
Slices are matched to the plan by their z position (ImagePositionPatient[2], tolerance 0.01 mm).

Output: <output-dir>/<class> cases/<class> case (n)/<class> case (k).png (the folder layout of IQ-OTH/NCCD),
plus image_manifest.csv (image_id, image_path, label) for extraction.py / run_grouping.py.

Example:

    python src/lidc_cohort/build_lidc_cohort.py --plan outputs/lidc_cohort/plan.csv \
        --dicom-dir data/lidc_dicom --output-dir data/LIDC-IDRI-rebuilt
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

WINDOW = (-1350.0, 150.0)


def to_png_array(ds, window=WINDOW, size=512) -> np.ndarray:
    hu = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    lo, hi = window
    img = np.clip((hu - lo) / (hi - lo) * 255.0, 0, 255).round().astype(np.uint8)
    if img.shape != (size, size):
        img = np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))
    return img


def index_series(folder: Path):
    import pydicom
    by_series = defaultdict(dict)
    for f in folder.rglob("*.dcm"):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        if getattr(ds, "Modality", "CT") != "CT" or not hasattr(ds, "ImagePositionPatient"):
            continue
        by_series[ds.SeriesInstanceUID][round(float(ds.ImagePositionPatient[2]), 2)] = f
    return by_series


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--dicom-dir", required=True, type=Path, help="Download folder for the DICOM series.")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--skip-download", action="store_true", help="Use DICOM files already in --dicom-dir.")
    ap.add_argument("--tolerance", type=float, default=0.01, help="z matching tolerance in mm.")
    args = ap.parse_args(argv)

    import pydicom

    rows = list(csv.DictReader(args.plan.open(encoding="utf-8-sig")))
    series = sorted({r["series_instance_uid"] for r in rows})
    if not args.skip_download:
        from idc_index import IDCClient
        args.dicom_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {len(series)} series to {args.dicom_dir} ...")
        IDCClient().download_from_selection(seriesInstanceUID=series, downloadDir=str(args.dicom_dir))

    files = index_series(args.dicom_dir)
    missing = [s for s in series if s not in files]
    if missing:
        raise SystemExit(f"{len(missing)} planned series not found in {args.dicom_dir}, e.g. {missing[0]}")

    manifest, written = [], 0
    for k, r in enumerate(rows, start=1):
        zmap = files[r["series_instance_uid"]]
        z = float(r["z_position"])
        z_found = min(zmap, key=lambda v: abs(v - z))
        if abs(z_found - z) > args.tolerance:
            raise SystemExit(f"no slice at z={z} in {r['series_instance_uid']} ({r['patient_id']}), closest {z_found}")
        out = args.output_dir / r["relative_path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(to_png_array(pydicom.dcmread(zmap[z_found]))).save(out)
        manifest.append({"image_id": f"lidc_rebuilt_{k:06d}", "image_path": r["relative_path"], "label": r["class"]})
        written += 1
    with (args.output_dir / "image_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "image_path", "label"])
        w.writeheader()
        w.writerows(manifest)
    print(f"Wrote {written} PNG files and image_manifest.csv to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
