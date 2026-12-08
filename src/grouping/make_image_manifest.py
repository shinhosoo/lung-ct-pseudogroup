r"""Build the image list CSV (image_id, image_path) that grouping/extraction.py expects.

The feature extractor (src/grouping/extraction.py: extract_features) reads a CSV with
image_id and image_path columns. image_path is relative to the dataset folder
(passed as image_root), image_id must be unique, and the row order becomes the order
of the feature array. This script writes that CSV. Standard library only.

Two ways to build it:

  1. From the assignment file (recommended for IQ-OTH/NCCD): the image IDs
     are exactly those of grouping_and_splits/pseudo_group_assignments.csv.

       python make_image_manifest.py --data "<IQ-OTH/NCCD folder>" \
           --from-assignments grouping_and_splits/pseudo_group_assignments.csv

  2. By scanning the dataset folder (when no assignment file exists, e.g. LIDC-IDRI):

       python make_image_manifest.py --data "<dataset folder>" --prefix img_

     Images are ordered by class folder (Benign/Bengin, Malignant, Normal), then by
     the numbers in their sub-folder and file names, and numbered img_000001, ...
     This is the rule behind 1,096 of the 1,097 IQ-OTH/NCCD IDs. The
     assignment file gives "Normal cases/Normal case (344).jpg" the ID idx_475 instead.

Output columns: image_id, image_path, label (label is extra and ignored by the extractor).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_ORDER = ("Benign", "Malignant", "Normal")


def class_of(relative_path: str) -> str:
    top = relative_path.replace("\\", "/").split("/")[0].strip().lower()
    if top.startswith(("benign", "bengin")):
        return "Benign"
    if top.startswith("malignant"):
        return "Malignant"
    if top.startswith("normal"):
        return "Normal"
    raise ValueError(f"Cannot tell the class of {relative_path!r} from its top folder")


def natural_key(relative_path: str):
    """Class order, then every path component compared with its numbers as integers,
    so 'case (2)' comes before 'case (10)'."""
    parts = []
    for part in relative_path.replace("\\", "/").split("/"):
        parts.append(tuple(int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", part)))
    return (CLASS_ORDER.index(class_of(relative_path)), parts)


def scan(data_root: Path) -> list[str]:
    files = []
    for path in data_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith("."):
            rel = path.relative_to(data_root).as_posix()
            try:
                class_of(rel)
            except ValueError:
                continue  # files outside the class folders (e.g. a README image)
            files.append(rel)
    return sorted(files, key=natural_key)


def read_assignments(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    path_column = "dataset_relative_path" if "dataset_relative_path" in rows[0] else "image_path"
    return [{"image_id": r["image_id"], "image_path": r[path_column]} for r in rows]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dataset folder that contains the class folders")
    p.add_argument("--from-assignments", help="pseudo_group_assignments.csv: reuse its image IDs")
    p.add_argument("--order", choices=("natural", "file"), default="natural",
                   help="row order: natural = class folder then numbers (default), file = as in the assignment file")
    p.add_argument("--prefix", default="img_", help="ID prefix when scanning (default img_)")
    p.add_argument("--digits", type=int, default=6)
    p.add_argument("--compare", help="assignment file to compare the generated IDs with (scan mode)")
    p.add_argument("--output", default="image_manifest.csv")
    a = p.parse_args(argv)

    root = Path(a.data).expanduser().resolve()
    if not root.is_dir():
        print(f"Dataset folder not found: {root}", file=sys.stderr)
        return 1

    if a.from_assignments:
        rows = read_assignments(Path(a.from_assignments))
        if a.order == "natural":
            rows.sort(key=lambda r: natural_key(r["image_path"]))
        on_disk = set(scan(root))
        listed = {r["image_path"] for r in rows}
        extra = sorted(on_disk - listed)
        if extra:
            print(f"note: {len(extra)} image(s) in the folder are not in the assignment file, e.g. {extra[:3]}")
    else:
        paths = scan(root)
        rows = [{"image_id": f"{a.prefix}{k:0{a.digits}d}", "image_path": rel} for k, rel in enumerate(paths, start=1)]

    # The same checks extract_features() performs, so problems show up now.
    if not rows:
        print("No images found.", file=sys.stderr)
        return 1
    ids = [r["image_id"] for r in rows]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        print(f"Duplicate image_id values: {duplicates[:5]}", file=sys.stderr)
        return 1
    missing = [r["image_path"] for r in rows if not (root / r["image_path"]).is_file()]
    if missing:
        print(f"{len(missing)} listed image(s) not found under {root}, e.g. {missing[:3]}", file=sys.stderr)
        return 1

    for r in rows:
        r["label"] = class_of(r["image_path"])
    output = Path(a.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "image_path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(r["label"] for r in rows)
    print(f"wrote {len(rows)} rows to {output}")
    print("  per class: " + ", ".join(f"{c} {counts.get(c, 0)}" for c in CLASS_ORDER))
    print(f"  first: {rows[0]['image_id']}  {rows[0]['image_path']}")
    print(f"  last:  {rows[-1]['image_id']}  {rows[-1]['image_path']}")

    if a.compare and not a.from_assignments:
        released = {r["image_path"]: r["image_id"] for r in read_assignments(Path(a.compare))}
        diff = [(r["image_path"], r["image_id"], released.get(r["image_path"])) for r in rows
                if released.get(r["image_path"]) != r["image_id"]]
        print(f"  IDs different from {Path(a.compare).name}: {len(diff)}")
        for d in diff[:5]:
            print(f"    {d[0]}: generated {d[1]}, released {d[2]}")

    if output.parent != root:
        print(f"Next step: extract_features(image_csv={output.name!r}, image_root={str(root)!r}, ...)")
        print("  (image_path is relative to the dataset folder, so pass it as image_root)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
