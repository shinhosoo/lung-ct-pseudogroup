#!/usr/bin/env bash
# Fixed 7:1:2 partition comparison on one image set. The group-disjoint splits in
# grouping_and_splits/splits_released exclude the ten images of the mixed-class pseudo-group (1,087 images).
# This script draws the image-level 7:1:2 split from the same 1,087 images, recomputes the cross-split
# similarity and trains the six CNN baselines with three seeds under both partitions.
# Each step skips outputs that already exist. Run from the repository root:
#
#   bash scripts/run_partition_matched.sh
#
# Environment variables: IQ_ROOT, KERAS_WEIGHTS, FEATURES (DINOv2 patch features of IQ-OTH/NCCD written by
# run_grouping_and_partition.sh, default outputs/partition/features/iq), OUT (default outputs/partition_matched),
# SEEDS (default "0 1 2"), SKIP_SSIM=1, SKIP_CNN=1, LIDC=1 (also repeat the LIDC-IDRI CNN comparison with SEEDS).

set -euo pipefail
IQ_ROOT=${IQ_ROOT:-"data/The IQ-OTHNCCD lung cancer dataset"}
LIDC_ROOT=${LIDC_ROOT:-data/LIDC-IDRI-rebuilt}
KERAS_WEIGHTS=${KERAS_WEIGHTS:-data/weights/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5}
FEATURES=${FEATURES:-outputs/partition/features/iq}
OUT=${OUT:-outputs/partition_matched}; SEEDS=${SEEDS:-"0 1 2"}
PY=${PY:-python}; export TF_CPP_MIN_LOG_LEVEL=2
[ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python
REL=grouping_and_splits/splits_released/split1
for p in "$IQ_ROOT" "$KERAS_WEIGHTS" "$FEATURES"; do [ -e "$p" ] || { echo "missing: $p"; exit 1; }; done
mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

# 1. Image-level 7:1:2 split of the 1,087 images of splits_released
IMG=$OUT/splits/iq_image_matched
[ -e $IMG/split1/test.csv ] || $PY src/grouping/make_splits.py --level image --image-seeds 0 --exclude-mixed \
  --assignments grouping_and_splits/pseudo_group_assignments.csv --output-dir $IMG
$PY - $IMG/split1 $REL <<'PYEOF'
import csv, sys
ids = lambda d: {r["image_id"] for p in ("train", "val", "test") for r in csv.DictReader(open(f"{d}/{p}.csv"))}
a, b = ids(sys.argv[1]), ids(sys.argv[2])
assert a == b, f"image sets differ: {len(a ^ b)} images"
print(f"same image set in both partitions: {len(a)} images")
PYEOF

# 2. Cross-split similarity (Tables 4-6)
REPS="dinov2_patch resnet50 phash"; [ "${SKIP_SSIM:-0}" = 1 ] || REPS="$REPS ssim"
[ -e $OUT/similarity/iq.json ] || { log "similarity"; $PY src/evaluation/cross_split_similarity.py \
  --image-split $IMG/split1 --group-split $REL --image-root "$IQ_ROOT" --dinov2-features "$FEATURES" \
  --resnet-weights "$KERAS_WEIGHTS" --representations $REPS --output $OUT/similarity/iq.json; }

# 3. CNN baselines, both partitions, all seeds (Table 8)
if [ "${SKIP_CNN:-0}" != 1 ]; then
  for model in VGG16 DenseNet201 Xception InceptionResNetV2 EfficientNetB0 ResNet50; do
    for cfg in "iq_image:$IMG/split1:$IQ_ROOT" "iq_group:$REL:$IQ_ROOT"; do
      IFS=: read -r name split root <<< "$cfg"
      for s in $SEEDS; do
        d=$OUT/baselines/$name/$model/s$s
        [ -e $d/test_metrics.json ] && continue
        log "baseline $name $model s$s"; mkdir -p $d
        $PY src/classification_keras/train_baseline_cnn.py --model $model --split-dir "$split" --image-root "$root" \
          --seed $s --output-dir $d > $d.log 2>&1 || log "  failed: $d.log"
      done
    done
  done
fi

# 4. Optional: the LIDC-IDRI comparison with the same seeds (Table 12)
if [ "${LIDC:-0}" = 1 ]; then
  P=${PARTITION:-outputs/partition}
  for model in VGG16 DenseNet201 Xception InceptionResNetV2 EfficientNetB0 ResNet50; do
    for cfg in "lidc_image:$P/splits/lidc_image/split1" "lidc_case:$P/splits/lidc_case/split1"; do
      IFS=: read -r name split <<< "$cfg"
      for s in $SEEDS; do
        d=$OUT/baselines/$name/$model/s$s
        [ -e $d/test_metrics.json ] && continue
        log "baseline $name $model s$s"; mkdir -p $d
        $PY src/classification_keras/train_baseline_cnn.py --model $model --split-dir "$split" --image-root "$LIDC_ROOT" \
          --seed $s --output-dir $d > $d.log 2>&1 || log "  failed: $d.log"
      done
    done
  done
fi

$PY scripts/summarize_partition.py --similarity $OUT/similarity/iq.json --baselines $OUT/baselines > $OUT/summary.md
log "done: $OUT/summary.md"
