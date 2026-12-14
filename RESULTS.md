# Results of the article and how they were produced

Every table and figure of the article is listed with the run that produced it, the released prediction file,
the partition and whether trained weights are stored. The run folders are those of the original server
(`outputs/...`); their names come from successive development versions and differ from the folder names that
the scripts in `scripts/` write today. The configuration of each run is the command of the script named in
the table. Prediction files are in `results/predictions/<run folder with / replaced by __>.csv.gz`.

Trained weights

* DINOv2-based runs (proposed model, its variants, the DINOv2 baselines and the MIL methods): the reported runs
  were made before `--save-ckpt` existed and stored only the predictions of the averaged weights. No weights
  exist for them. Runs made later with `--save-ckpt` are new runs, not copies of the reported ones.
* CNN baselines (`train_baseline_cnn.py`) and the ResNet50 classifiers with pseudo-group context
  (`train_keras_cached.py`) save `best_model.keras` in their run folder. The last column states whether it is archived.

Read-outs: bag = group read-out, img = image read-out, img+group = image read-out averaged with its group mean.
Internal values are the mean over the 15 trained instances / the seed-ensemble value of the pooled folds.

## IQ-OTH/NCCD partitions and LIDC-IDRI cohort

| Article | Content | Result files | Script | Partition | Weights |
|---|---|---|---|---|---|
| Tables 4-6 | Cross-split similarity, IQ-OTH/NCCD | `outputs/partition_matched/similarity/iq.json` | `run_partition_matched.sh` step 2 | image-level 7:1:2 split of the 1,087 images of `splits_released/split1` (`outputs/partition_matched/splits/iq_image_matched`) vs. `splits_released/split1` | - |
| Table 7 | Reconstruction vs. LIDC-IDRI cases | `outputs/rebuilt/grouping/lidc/external_clustering.json` | `run_grouping_and_partition.sh` step 7 | - | - |
| Table 8 | CNN, image-level vs. group-disjoint, seeds 0-2 | `outputs/partition_matched/baselines/{iq_image,iq_group}/<model>/s<seed>/test_metrics.json` | `run_partition_matched.sh` step 3 | as Tables 4-6 | `best_model.keras` per run |
| Tables 9-11 | Cross-split similarity, LIDC-IDRI | `outputs/rebuilt/similarity/lidc.json` | `run_grouping_and_partition.sh` step 4 | `outputs/rebuilt/splits/{lidc_image,lidc_case}/split1` (888 slices) | - |
| Table 12 | CNN on LIDC-IDRI, seed 0 | `outputs/rebuilt/baselines/{lidc_image,lidc_case}/<model>/test_metrics.json` | `train_baseline_cnn.py` | as Tables 9-11 | `best_model.keras` per run |
| Table A.16 | LIDC-IDRI cohort | `grouping_and_splits/lidc_rebuilt/`, `grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv` | `src/lidc_cohort/` | - | - |

## Classification (five group-disjoint folds `grouping_and_splits/splits_sgkf5`, seeds 0-2, LIDC-IDRI without retraining)

| Article | Row | Run folder | Read-out | Internal | LIDC-IDRI |
|---|---|---|---|---|---|
| Tables 15-17, 20, A.7 | DINOv2 class token | `protocol888_v3b/cls_none` | bag | 0.661 / 0.658 | 0.238 |
| Tables 15-17 | DINOv2 attention MIL, image only | `protocol888_v3b/h_attn_img` | bag | 0.684 / 0.702 | 0.248 |
| Tables 15-17, A.8 | Earlier hierarchical model | `protocol888_v3b/current` | img+group | 0.707 / 0.710 | 0.232 |
| Tables 15-18, 20, A.8-A.10 | Proposed, frozen encoder | `protocol888_v3b/final` (identical predictions in `hiermil_v5/vits14/ft0`) | bag | 0.718 / 0.725 | 0.259 |
| Tables 15-20, A.10, Fig. 4 | Proposed | `hiermil_v5/vits14/ft1_lr5` (identical predictions in `hiermil_v6/ref`, `hiermil_v8/a100`, `hiermil_v9/ref` internally) | bag | 0.741 / 0.761 | 0.303 |
| Table 16 | Witness-aware learning instead / without patch-path dropout | `protocol888_v3b/h_minus_pdrop` | bag | 0.699 / 0.706 | 0.248 |
| Table 16 | Without witness weighting | `protocol888_v3b/h_minus_witness` | bag | 0.714 / 0.705 | 0.264 |
| Table 16 | Without shared aggregation | `protocol888_v3b/h_minus_shared` | bag | 0.648 / 0.681 | 0.319 |
| Table 16 | Without group learning | `protocol888_v3b/h_minus_group` | img+group | 0.683 / 0.694 | 0.243 |
| Tables 16-17 | Without harmonization: class token, attention MIL, earlier model, frozen encoder, proposed | `protocol888/n_cls`, `n_attn_img`, `n_earlier`, `n_frozen`, `n_proposed` | as above | - | 0.218, 0.220, 0.203, 0.230, 0.235 |
| Tables 15, 17 | ResNet50, DenseNet201 (five folds) | folds 1-3 `context_v2/sgkf{1,2,3}/baseline_{ResNet50,DenseNet201}_s{0,1,2}`, folds 4-5 `hiermil/baselines/sgkf5_{4,5}/{ResNet50,DenseNet201}_s{0,1,2}` | image | 0.648, 0.635 | - (weights not stored) |
| Table 17 | ResNet50, ResNet50 with gated context (7:1:2) | `rebuilt/external/resnet50_baseline`, `rebuilt/external/full` (`external_metrics.json`, `lidc_predictions.csv`) | image | - | 0.204, 0.252 |
| Tables 18, A.11 | ABMIL, CLAM-SB, DSMIL, TransMIL, image bags | `mil_baselines/{abmil,clam,dsmil,transmil}_patch` | img | 0.682, 0.680, 0.673, 0.635 | 0.231, 0.206, 0.304, 0.265 |
| Tables 18, A.11 | same, pseudo-group bags | `mil_baselines/{abmil,clam,dsmil,transmil}_group` | bag | 0.715, 0.719, 0.700, 0.695 | 0.275, 0.284, 0.235, 0.219 |
| Table 20 | Image-level five-fold partition | `image_split/{cls_none,frozen,proposed}` | bag | 0.755, 0.826, 0.936 | 0.242, 0.256, 0.307 |
| Table A.8 | ViT-B/14 | `protocol888_v3b/{vitb_cls_none,vitb_current,vitb_final}` | as ViT-S/14 | - | - |
| Table A.9 | Position-wise alignment, rho = 0.3, intensity augmentation | `protocol888_v3b/{h_pos,h_rho03_pos,final_aug}` | bag | 0.718, 0.718, 0.723 | 0.260, 0.262, 0.277 |
| Table A.10 | Encoder adaptation | `hiermil_v5/vits14/{ft0,ft1,ft1_l2sp,ft1_lr5,ft2}` | bag | 0.718, 0.712, 0.712, 0.741, 0.727 | 0.259, 0.287, 0.286, 0.303, 0.289 |
| Table A.10 | Seeds 3-5 | `hiermil_v5_seeds/vits14/{ft0,ft1_lr5}` | bag | 0.697, 0.752 | 0.275, 0.299 |
| Table A.13 | Without token standardization of external tokens | `align_none/{proposed,clam_group,abmil_group,dsmil_patch}` | bag | - | 0.350, 0.314, 0.308, 0.325 |
| Table A.13 | Equal priors | `labelshift/{hiermil_v5_vits14_ft1_lr5,mil_baselines_clam_group,mil_baselines_abmil_group,mil_baselines_dsmil_patch}_uniform` | bag | - | 0.316, 0.306, 0.308, 0.351 |
| Appendix A.4 | Histogram matching per cohort or without it | `hiermil_v9/ls_rebuilt_hmc`, `hiermil_v9/ls_rebuilt_bg` | bag | - | - |

Folders not listed above (for example `hiermil_v3`, `hiermil_v6` to `hiermil_v16`, `protocol888/h_*`,
`mil_baselines_ft`, `labelshift/*_em`) are development runs that are not reported in the article. Table 19,
Fig. 4c,d and Tables A.12-A.14 are computed from the prediction files of the runs above with
`scripts/run_external_analysis.sh` and `src/evaluation/subtask_auc_bootstrap.py`.

## Released prediction files

Each `results/predictions/<run>.csv.gz` has one row per run, split, seed, cohort and image:
`run, split, seed, cohort, image_id, label, group, img_B, img_M, img_N, bag_B, bag_M, bag_N`.
Internal image identifiers are those of `grouping_and_splits/pseudo_group_assignments.csv`, external ones those
of `grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv`. The files were written from the original
result files, whose predictions follow the row order of the partition's `test.csv` and of the LIDC-IDRI token
file, after checking that the stored labels agree with both (`results/run_index.csv` lists every run with its
partition and Macro-F1 values).

Runs made with the current scripts store the image identifiers (`test_image_ids`, `ext/<name>/image_ids`) and the
full configuration (`config`) in the result file. With `--save-ckpt DIR` they also store the averaged weights of
every seed, and `--eval-ckpt DIR` evaluates stored weights without training.
