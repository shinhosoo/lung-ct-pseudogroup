#!/usr/bin/env bash
# Pseudo-group reconstruction, partitions, cross-split similarity, CNN partition comparison and external
# clustering validation. Each step skips outputs that already exist. Run from the repository root:
#
#   bash scripts/run_grouping_and_partition.sh
#
# Environment variables: IQ_ROOT, LIDC_ROOT, LIDC_MANIFEST, KERAS_WEIGHTS (Keras ResNet50 notop .h5),
# TORCH_HOME (offline DINOv2: hub/facebookresearch_dinov2_main and hub/checkpoints/dinov2_vits14_pretrain.pth),
# OUT (default outputs/partition), SEEDS (default "0 1 2"), SKIP_BASELINES=1, SKIP_SSIM=1.

set -euo pipefail
IQ_ROOT=${IQ_ROOT:-"data/The IQ-OTHNCCD lung cancer dataset"}
LIDC_ROOT=${LIDC_ROOT:-data/LIDC-IDRI-rebuilt}
KERAS_WEIGHTS=${KERAS_WEIGHTS:-data/weights/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5}
TORCH_HOME=${TORCH_HOME:-data/weights/torch}
for p in "$IQ_ROOT" "$LIDC_ROOT" "$KERAS_WEIGHTS"; do [ -e "$p" ] || { echo "missing: $p"; exit 1; }; done
DINO_ARGS=()
if [ -d "$TORCH_HOME/hub/facebookresearch_dinov2_main" ]; then
  DINO_ARGS=(--torch-home "$TORCH_HOME" --repo facebookresearch/dinov2:main)
fi
OUT=${OUT:-outputs/partition}; SEEDS=${SEEDS:-"0 1 2"}
PY=${PY:-python}; export TF_CPP_MIN_LOG_LEVEL=2
[ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python
M=grouping_and_splits/manifests; REL=grouping_and_splits/splits_released
LIDC_MANIFEST=${LIDC_MANIFEST:-$M/lidc_rebuilt_image_manifest.csv}
mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
done_() { [ -e "$1" ]; }

# 1. DINOv2 patch features
for ds in iq lidc; do
  root=$([ $ds = iq ] && echo "$IQ_ROOT" || echo "$LIDC_ROOT")
  manifest=$([ $ds = iq ] && echo "$M/iq_image_manifest.csv" || echo "$LIDC_MANIFEST")
  done_ "$OUT/features/$ds/patch_layer_8.npz" || { log "features $ds"; $PY src/grouping/run_extraction.py \
    --manifest "$manifest" --image-root "$root" --output-dir "$OUT/features/$ds" ${DINO_ARGS[@]+"${DINO_ARGS[@]}"}; }
done

# 2. Pseudo-group reconstruction (CPU, in the background)
group() {
  done_ "$OUT/grouping/$1/summary.json" || $PY src/grouping/run_grouping.py --features-dir "$OUT/features/$1" --mmap \
    --bridge-quantiles 2.5 10 --output "$OUT/grouping/$1/pseudo_group_assignments.csv" \
    --summary "$OUT/grouping/$1/summary.json" > "$OUT/grouping_$1.log" 2>&1
}
mkdir -p "$OUT/grouping"
log "pseudo-group reconstruction (background)"
( group iq; group lidc ) & GROUPING_PID=$!

# 3. Image-level partition of IQ-OTH/NCCD, image-level and case-disjoint partitions of LIDC-IDRI
done_ "$OUT/splits/iq_image/split1/test.csv" || $PY src/grouping/make_splits.py --level image --image-seeds 0 \
  --assignments grouping_and_splits/pseudo_group_assignments.csv --output-dir "$OUT/splits/iq_image"
$PY - "$LIDC_MANIFEST" "$OUT/splits/lidc_all.csv" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "dataset_relative_path", "pseudo_group_id"])
    w.writerows([[r["image_id"], r["image_path"], "-"] for r in rows])
PYEOF
done_ "$OUT/splits/lidc_image/split1/test.csv" || $PY src/grouping/make_splits.py --level image --image-seeds 0 \
  --assignments "$OUT/splits/lidc_all.csv" --output-dir "$OUT/splits/lidc_image"
done_ "$OUT/splits/lidc_case/split1/test.csv" || $PY src/grouping/make_splits.py --group-from-path-level 2 \
  --test-folds 1 --assignments "$OUT/splits/lidc_all.csv" --output-dir "$OUT/splits/lidc_case"

# 4. Cross-split similarity
REPS="dinov2_patch resnet50 phash"; [ "${SKIP_SSIM:-0}" = 1 ] || REPS="$REPS ssim"
done_ "$OUT/similarity/iq.json" || { log "similarity iq"; $PY src/evaluation/cross_split_similarity.py \
  --image-split "$OUT/splits/iq_image/split1" --group-split $REL/split1 --image-root "$IQ_ROOT" \
  --dinov2-features "$OUT/features/iq" --resnet-weights "$KERAS_WEIGHTS" --representations $REPS --output "$OUT/similarity/iq.json"; }
done_ "$OUT/similarity/lidc.json" || { log "similarity lidc"; $PY src/evaluation/cross_split_similarity.py \
  --image-split "$OUT/splits/lidc_image/split1" --group-split "$OUT/splits/lidc_case/split1" --image-root "$LIDC_ROOT" \
  --dinov2-features "$OUT/features/lidc" --resnet-weights "$KERAS_WEIGHTS" --representations $REPS --output "$OUT/similarity/lidc.json"; }

# 5. CNN baselines under image-level and group- or case-disjoint partitioning
if [ "${SKIP_BASELINES:-0}" != 1 ]; then
  for model in VGG16 DenseNet201 Xception InceptionResNetV2 EfficientNetB0 ResNet50; do
    for cfg in "iq_image:$OUT/splits/iq_image/split1:$IQ_ROOT" "iq_group:$REL/split1:$IQ_ROOT" \
               "lidc_image:$OUT/splits/lidc_image/split1:$LIDC_ROOT" "lidc_case:$OUT/splits/lidc_case/split1:$LIDC_ROOT"; do
      IFS=: read -r name split root <<< "$cfg"
      d="$OUT/baselines/$name/$model"
      done_ "$d/test_metrics.json" || { log "baseline $name $model"; mkdir -p "$d"; $PY src/classification_keras/train_baseline_cnn.py \
        --model $model --split-dir "$split" --image-root "$root" --output-dir "$d" > "$d.log" 2>&1; }
    done
  done
fi

# 6. Earlier ResNet50 classifier with gated leave-one-out pseudo-group context (and its image-only variant)
train() {
  done_ "$OUT/resnet_context/$2/test_metrics.json" || { log "resnet context $2"; $PY src/classification_keras/train_keras_cached.py \
    --train-csv "$1/train.csv" --val-csv "$1/val.csv" --test-csv "$1/test.csv" --dataset-root "$IQ_ROOT" \
    --imagenet-weights "$KERAS_WEIGHTS" --cache-dir "$OUT/cache" --output-dir "$OUT/resnet_context/$2" \
    --variant "$3" --seed "$4" > "$OUT/resnet_context/$2.log" 2>&1; }
}
mkdir -p "$OUT/resnet_context"
for seed in $SEEDS; do
  for v in full image_only random_context; do train $REL/split1 "split1_${v}_s$seed" $v $seed; done
done

# 7. External clustering validation and external evaluation of the ResNet50 models
log "waiting for the reconstruction"; wait $GROUPING_PID
$PY src/evaluation/external_clustering.py --assignments "$OUT/grouping/lidc/pseudo_group_assignments.csv" \
  --output "$OUT/grouping/lidc/external_clustering.json"
first_seed=${SEEDS%% *}
done_ "$OUT/external/resnet_context/external_metrics.json" || $PY src/classification_keras/evaluate_external.py \
  --run-dir "$OUT/resnet_context/split1_full_s$first_seed" --lidc-root "$LIDC_ROOT" \
  --lidc-assignments "$OUT/grouping/lidc/pseudo_group_assignments.csv" --imagenet-weights "$KERAS_WEIGHTS" \
  --output-dir "$OUT/external/resnet_context"
[ -e "$OUT/baselines/iq_group/ResNet50/best_model.keras" ] && { done_ "$OUT/external/resnet50/external_metrics.json" || \
  $PY src/classification_keras/evaluate_external.py --keras-model "$OUT/baselines/iq_group/ResNet50/best_model.keras" \
    --lidc-root "$LIDC_ROOT" --lidc-assignments "$OUT/grouping/lidc/pseudo_group_assignments.csv" \
    --output-dir "$OUT/external/resnet50"; }
log "done"
