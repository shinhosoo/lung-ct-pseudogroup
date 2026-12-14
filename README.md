# When High Accuracy Fails to Transfer: Group-Disjoint Evaluation and Acquisition Bias in Lung CT Classification

Public 2D lung CT collections are often released as individual slices without patient or case identifiers.
Related slices can then fall on both sides of a train/test split, and a classifier can exploit acquisition
properties that differ between classes. This repository contains the code for two parts of the paper.
The first is similarity-aware pseudo-group reconstruction, which groups related slices from DINOv2 patch
features and uses the groups as indivisible units for group-disjoint evaluation. The second is a
cohort-harmonized pseudo-group learner for three-class classification (Benign, Malignant, Normal), evaluated on
IQ-OTH/NCCD and, without retraining, on an external LIDC-IDRI cohort.

## Method

The reconstruction code is in `src/grouping` and is described step by step in [ALGORITHM.md](ALGORITHM.md).
Slices are compared by the same-position patch similarity of DINOv2 ViT-S/14 features from the ninth
transformer block (index 8), together with a spatial-continuity score. Strict seed groups are formed from
mutual top-3 relations, remaining singletons are attached to seed groups under stringent criteria, and groups are then merged conservatively on the basis of strict, adaptive and singleton-rescue relations up to a maximum group size.

The classifier is in `src/classification`. Target images are harmonized without labels by background
completion, histogram matching to the gray-level distribution of the source cohort and per-dimension
standardization of the tokens. The last transformer block of the DINOv2 ViT-S/14 encoder is adapted with a
learning rate of 5e-5, and patch tokens are pooled by gated attention with token dropout and patch-path
dropout. The group prediction is an attention-weighted average of the image predictions, and the model is
trained with image and group labels. In Benign and Malignant groups only the most typical half of the slices
keeps full image-loss weight. Weights are averaged over the last ten epochs, and every image receives the
prediction of its pseudo-group.

## Repository layout

```
grouping_and_splits/
  pseudo_group_assignments.csv     fixed pseudo-group assignment of IQ-OTH/NCCD (1,097 images, 120 groups)
  splits_released/                 7:1:2 group-disjoint splits (partition analysis, 1,087 images without
                                   the ten images of the mixed-class pseudo-group)
  splits_sgkf5/                    five-fold group-disjoint partition (classification)
  manifests/                       image lists of IQ-OTH/NCCD and of the LIDC-IDRI cohort (888 slices)
  lidc_rebuilt/plan.csv            LIDC-IDRI slices with patient, series UID, slice position and ratings
src/grouping/                      feature extraction, reconstruction, partitioning
src/evaluation/                    cross-split similarity, external clustering validation, bootstrap
src/lidc_cohort/                   construction of the LIDC-IDRI cohort
src/classification/                token extraction, proposed model, frozen-encoder variant, MIL baselines
src/classification_keras/          CNN baselines and the ResNet50 classifier with pseudo-group context
scripts/                           pipelines and summaries
scripts/analysis/                  analyses of the external ranking inversion
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The classification code loads DINOv2 from a local copy.

```bash
mkdir -p data/weights/torch/hub/checkpoints
git clone https://github.com/facebookresearch/dinov2 data/weights/torch/hub/facebookresearch_dinov2_main
wget -P data/weights/torch/hub/checkpoints https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
```

The Keras code needs `resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5` in `data/weights/`.

## Data

IQ-OTH/NCCD is available from <https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset> and
is expected in `data/The IQ-OTHNCCD lung cancer dataset/`.

The external LIDC-IDRI cohort (57 cases, 316 Benign, 279 Malignant and 293 Normal slices) is built from the
public collection.

```bash
pip install -r requirements-lidc.txt
bash scripts/rebuild_lidc_cohort.sh      # writes data/LIDC-IDRI-rebuilt/
```

The selection protocol is described in `src/lidc_cohort/plan_lidc_cohort.py` and in Appendix A.5 of the paper, and the resulting slice list is
`grouping_and_splits/lidc_rebuilt/plan.csv`.

## Running the experiments

All scripts are run from the repository root and skip outputs that already exist.

```bash
bash scripts/run_grouping_and_partition.sh   # reconstruction, partitions, cross-split similarity,
                                             # CNN partition comparison, external clustering validation
bash scripts/run_classification.sh           # tokens, proposed model, ablation, harmonization probe,
                                             # CNN baselines on the five folds
bash scripts/run_comparisons.sh              # MIL baselines, image-level partition, ViT-B/14
bash scripts/run_external_analysis.sh        # analyses of the external ranking inversion (appendix)
bash scripts/run_partition_matched.sh        # 7:1:2 comparison with the image-level split drawn from the
                                             # same 1,087 images, CNN baselines with three seeds
```

[RESULTS.md](RESULTS.md) maps every table of the article to its result files, run configuration and partition,
and states for which runs trained weights are stored.

Classification results are written to `outputs/classification/<run>/split{1..5}.json` (test and external
probabilities of every seed). They are summarized with

```bash
python scripts/summarize_classification.py --ext lidc --ref outputs/classification/proposed:bag \
    outputs/classification/frozen outputs/classification/proposed
```

The summary reports internal Macro-F1 (per-seed mean and pooled), class-wise recall, external Macro-F1 (mean over
trained instances and seed/fold ensemble), the two-level external analysis (Normal-vs-nodule-case and
Benign-vs-Malignant AUC, computed with case labels) and paired cluster-bootstrap differences.

A single run of the proposed model on one fold looks like this.

```bash
python src/classification/train_pseudogroup.py --tokens outputs/tokens/vits14/iq_d11.npz --depth 11 \
    --ft-blocks 1 --ft-lr 5e-5 --split-dir grouping_and_splits/splits_sgkf5/split1 \
    --pool attn --bag shared --witness 0.5 --patch-drop 0.5 \
    --lidc lidc=outputs/tokens/vits14/lidc_d11.npz=grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
    --output outputs/classification/proposed/split1.json
```

## Notes

`grouping_and_splits/pseudo_group_assignments.csv` is the fixed reconstruction result (120 pseudo-groups) on which
all partitions are based. Re-extracting the DINOv2 features and re-running the reconstruction gives 117 groups
(Adjusted Rand Index 0.997). Three pairs of groups are merged and none is split, because small numerical
differences in the features shift the calibrated merge thresholds.

Pseudo-groups are reconstructed from image similarity only. They mark potentially related images and are not
verified patient identities. LIDC-IDRI labels are radiologist malignancy ratings (median of at least three
readers), not pathological diagnoses.

## License and data use

IQ-OTH/NCCD and LIDC-IDRI are subject to their own terms of use. LIDC-IDRI data must be used in accordance with
the TCIA Data Usage Policy.
