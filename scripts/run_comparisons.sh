#!/usr/bin/env bash
# Comparisons that use the tokens and runs of run_classification.sh: MIL baselines (ABMIL, CLAM-SB, DSMIL,
# TransMIL), training on an image-level five-fold partition, and a frozen ViT-B/14 encoder.
# Run from the repository root after run_classification.sh:
#
#   bash scripts/run_comparisons.sh

set -uo pipefail
IQ_ROOT=${IQ_ROOT:-"data/The IQ-OTHNCCD lung cancer dataset"}
LIDC_ROOT=${LIDC_ROOT:-data/LIDC-IDRI-rebuilt}
TH=${TORCH_HOME:-data/weights/torch}
OUT=${OUT:-outputs/classification}; TOK=${TOK:-outputs/tokens}; T=$TOK/vits14; TB=$TOK/vitb14
PY=${PY:-python}; [ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python
M=grouping_and_splits/manifests; IM=$M/iq_image_manifest.csv; LM=$M/lidc_rebuilt_image_manifest.csv
SPL=grouping_and_splits/splits_sgkf5; IMG=grouping_and_splits/splits_image5; REF=$TOK/iq_ref_cdf.npy
FINAL="--pool attn --bag shared --witness 0.5 --patch-drop 0.5"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run_comparisons.log"; }
mkdir -p "$OUT"

# 1. MIL baselines with pseudo-group bags (group) or image bags (patch)
for agg in abmil clam dsmil transmil; do for level in group patch; do
  name=mil/${agg}_$level; mkdir -p $OUT/$name
  extra=""; [ $level = group ] && extra="--patch-drop 0.5"
  for k in 1 2 3 4 5; do
    o=$OUT/$name/split$k.json; [ -e $o ] && continue; log "$name split$k"
    $PY src/classification/train_mil_baselines.py --agg $agg --level $level $extra --tokens $T/iq.npz \
      --split-dir $SPL/split$k --lidc-align global --lidc lidc=$T/lidc.npz=$LM --output $o > ${o%.json}.log 2>&1 \
      || log "  failed: ${o%.json}.log"
  done
done; done
$PY scripts/summarize_classification.py --ext lidc --ref $OUT/frozen:bag \
  $(for a in abmil clam dsmil transmil; do for l in group patch; do echo $OUT/mil/${a}_$l; done; done) $OUT/frozen \
  > $OUT/summary_mil.md

# 2. Image-level five-fold partition (pseudo-groups ignored when splitting)
[ -e $IMG/split5/test.csv ] || $PY src/grouping/make_image_kfold.py --source $SPL/split1 --output-dir $IMG
for k in 1 2 3 4 5; do
  for spec in "image_split/cls|--pool cls --bag none" "image_split/frozen|$FINAL"; do
    IFS='|' read name opts <<< "$spec"; mkdir -p $OUT/$name; o=$OUT/$name/split$k.json; [ -e $o ] && continue
    log "$name split$k"
    $PY src/classification/train_pseudogroup_frozen.py --tokens $T/iq.npz --split-dir $IMG/split$k $opts --lidc-align global \
      --lidc lidc=$T/lidc.npz=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
  done
  mkdir -p $OUT/image_split/proposed; o=$OUT/image_split/proposed/split$k.json
  [ -e $o ] || { log "image_split/proposed split$k"; $PY src/classification/train_pseudogroup.py --tokens $T/iq_d11.npz \
      --depth 11 --ft-blocks 1 --ft-lr 5e-5 --torch-home "$TH" --split-dir $IMG/split$k $FINAL --lidc-align global \
      --lidc lidc=$T/lidc_d11.npz=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"; }
done
$PY scripts/summarize_classification.py --ext lidc $OUT/image_split/cls $OUT/image_split/frozen $OUT/image_split/proposed \
  > $OUT/summary_image_split.md

# 3. Frozen ViT-B/14 encoder
mkdir -p $TB
[ -e $TB/iq.npz ] || $PY src/classification/extract_tokens.py --manifest $IM --image-root "$IQ_ROOT" --torch-home "$TH" \
  --arch vitb14 --harmonize bg --output $TB/iq.npz
[ -e $TB/lidc.npz ] || $PY src/classification/extract_tokens.py --manifest $LM --image-root "$LIDC_ROOT" --torch-home "$TH" \
  --arch vitb14 --harmonize hm --ref-cdf $REF --output $TB/lidc.npz
for spec in "vitb/cls|--pool cls --bag none" "vitb/earlier|--pool attn --bag sep" "vitb/frozen|$FINAL"; do
  IFS='|' read name opts <<< "$spec"; mkdir -p $OUT/$name
  for k in 1 2 3 4 5; do
    o=$OUT/$name/split$k.json; [ -e $o ] && continue; log "$name split$k"
    $PY src/classification/train_pseudogroup_frozen.py --tokens $TB/iq.npz --split-dir $SPL/split$k $opts --lidc-align global \
      --lidc lidc=$TB/lidc.npz=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
  done
done
$PY scripts/summarize_classification.py --ext lidc $OUT/vitb/cls $OUT/vitb/earlier $OUT/vitb/frozen > $OUT/summary_vitb.md
log "done"
