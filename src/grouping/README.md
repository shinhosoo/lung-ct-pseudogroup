# Image manifest for DINOv2 feature extraction

Pseudo-group reconstruction starts from DINOv2 patch features
(`extraction.py`, `extract_features`). The extractor reads an image manifest, a CSV
file that lists the images to process. `make_image_manifest.py` builds this CSV from a dataset
folder.

```
dataset folder ──► make_image_manifest.py ──► image manifest CSV ──► extraction.py ──► patch features (.npz)
                                                                                     └─► image_index.csv
```

## Manifest format

| Column | Required | Meaning |
|---|---|---|
| `image_id` | yes | Unique image identifier. Reconstruction outputs refer to images by this ID. |
| `image_path` | yes | Path of the image relative to the dataset folder (passed to the extractor as `image_root`). |
| `label` | no | Class (Benign, Malignant, Normal). Ignored by the extractor. |

The row order becomes the order of the feature array. `extract_features` rejects a
manifest with duplicate `image_id` values or with paths that do not exist, and
`make_image_manifest.py` performs the same checks before writing.

## Manifests in this repository

| File | Dataset | Images | IDs |
|---|---|---|---|
| `grouping_and_splits/manifests/iq_image_manifest.csv` | IQ-OTH/NCCD (Kaggle release) | 1,097 (Benign 120, Malignant 561, Normal 416) | Taken from `grouping_and_splits/pseudo_group_assignments.csv` |
| `grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv` | LIDC-IDRI external cohort (`scripts/rebuild_lidc_cohort.sh`) | 888 (Benign 316, Malignant 279, Normal 293, 57 cases) | `lidc_rebuilt_000001` … `lidc_rebuilt_000888` |

Rows are ordered by class folder (Benign, Malignant, Normal) and then by the numbers in
the sub-folder and file names, so that `case (2)` precedes `case (10)`.

## Building a manifest

Python 3 standard library only.

For IQ-OTH/NCCD, build the manifest from the assignment file so that the image IDs of
`pseudo_group_assignments.csv` are kept.

```bash
python src/grouping/make_image_manifest.py \
    --data "/path/to/The IQ-OTHNCCD lung cancer dataset" \
    --from-assignments grouping_and_splits/pseudo_group_assignments.csv \
    --output grouping_and_splits/manifests/iq_image_manifest.csv
```

Without an assignment file, scan the dataset folder.

```bash
python src/grouping/make_image_manifest.py \
    --data data/LIDC-IDRI-rebuilt --prefix lidc_rebuilt_ \
    --output grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv
```

The expected folder layouts are shown below.

```
The IQ-OTHNCCD lung cancer dataset/          LIDC-IDRI-rebuilt/
├── Bengin cases/Bengin case (1).jpg          ├── Benign cases/Benign case (1)/Benign case (1).png
├── Malignant cases/...                       ├── Malignant cases/<case folder>/...
└── Normal cases/...                          └── Normal cases/<case folder>/...
```

The class is read from the top-level folder name (`Benign`/`Bengin`, `Malignant`, `Normal`).
Files outside these folders are ignored.

`--order file` keeps the row order of the assignment file, `--compare <file>` reports
scanned IDs that differ from an assignment file, and `--prefix` and `--digits` set the ID
format for scanning.

### Note on the IQ-OTH/NCCD image IDs

1,096 of the 1,097 IDs follow the scanning rule (`img_000001` …, in class and
file-number order). `Normal cases/Normal case (344).jpg` has the ID `idx_475` instead,
and the IDs of the 72 later Normal images are shifted by one. Scanning therefore yields
73 IDs that differ from the assignment file. Build the IQ-OTH/NCCD manifest with
`--from-assignments` to keep the IDs.

## Feature extraction

```python
from pathlib import Path
from grouping.extraction import extract_features   # run with src/ on the Python path

extract_features(
    image_csv=Path("grouping_and_splits/manifests/iq_image_manifest.csv"),
    output_dir=Path("features/iq"),
    image_root=Path("/path/to/The IQ-OTHNCCD lung cancer dataset"),
    device="cpu",
)
```

`image_root` is needed because the manifest is not stored inside the dataset folder.
The extractor writes `patch_layer_8.npz` and `image_index.csv` to `output_dir`.

## Data sources

- IQ-OTH/NCCD: https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset
  (the release contains 1,097 images in three class folders, although its description file mentions 1,190)
- LIDC-IDRI: https://www.cancerimagingarchive.net/collection/lidc-idri/
  (the 888-slice external cohort is built with `scripts/rebuild_lidc_cohort.sh`)
