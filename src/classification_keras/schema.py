"""Split-file records for the Keras training code.

  ImageRecord     .image_id, .image_path, .label_index, .group_id
  read_split_csv  read_split_csv(csv_path, dataset_root, verify_images) -> list[ImageRecord]
  audit_splits    audit_splits({"train": [...], "val": [...], ...}) -> dict. Raises when a pseudo-group or an
                  image is shared by two subsets

Split CSV columns: split, pseudo_group_id, image_id, relative_path, filename, label, label_index.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    image_path: str
    label_index: int
    group_id: str
    relative_path: str = ""


def read_split_csv(csv_path, dataset_root, verify_images: bool = True) -> list[ImageRecord]:
    csv_path, root = Path(csv_path), Path(dataset_root)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    need = {"image_id", "relative_path", "label_index", "pseudo_group_id"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{csv_path}: needs columns {sorted(need)}")
    records = [
        ImageRecord(
            image_id=row["image_id"],
            image_path=str(root / row["relative_path"]),
            label_index=int(row["label_index"]),
            group_id=row["pseudo_group_id"],
            relative_path=row["relative_path"],
        )
        for row in rows
    ]
    ids = [r.image_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{csv_path}: duplicate image_id values")
    if verify_images:
        missing = [r.image_path for r in records if not Path(r.image_path).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images listed in {csv_path} not found, e.g. {missing[0]}")
    return records


def audit_splits(splits: dict[str, list[ImageRecord]]) -> dict[str, object]:
    group_owner: dict[str, str] = {}
    image_owner: dict[str, str] = {}
    shared_groups, shared_images = set(), set()
    for name, records in splits.items():
        for r in records:
            if group_owner.setdefault(r.group_id, name) != name:
                shared_groups.add(r.group_id)
            if image_owner.setdefault(r.image_id, name) != name:
                shared_images.add(r.image_id)
    report = {
        "performed": True,
        "scope": "/".join(splits),
        "subsets": {
            name: {
                "images": len(records),
                "groups": len({r.group_id for r in records}),
                "label_counts": dict(sorted(Counter(r.label_index for r in records).items())),
            }
            for name, records in splits.items()
        },
        "shared_groups": sorted(shared_groups),
        "shared_images": sorted(shared_images),
        "group_disjoint": not shared_groups and not shared_images,
    }
    if not report["group_disjoint"]:
        raise ValueError(f"Subsets share {len(shared_groups)} pseudo-groups and {len(shared_images)} images")
    return report
