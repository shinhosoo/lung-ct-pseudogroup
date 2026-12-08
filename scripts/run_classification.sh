#!/usr/bin/env bash
# Classification experiments on the five group-disjoint folds of IQ-OTH/NCCD with external evaluation on the
# LIDC-IDRI cohort: harmonized tokens, the proposed model, its frozen-encoder variant, the component ablation,
# models without harmonization, the harmonization probe, CNN baselines and the image statistics of the external
# cohort. Each step skips outputs that already exist. Run from the repository root:
#
#   bash scripts/run_classification.sh
#
# Environment variables: IQ_ROOT, LIDC_ROOT, TORCH_HOME (DINOv2 code and weights), OUT (default
# outputs/classification), TOK (default outputs/tokens), SKIP_CNN=1.

set -uo pipefail
IQ_ROOT=${IQ_ROOT:-"data/The IQ-OTHNCCD lung cancer dataset"}
LIDC_ROOT=${LIDC_ROOT:-data/LIDC-IDRI-rebuilt}
TH=${TORCH_HOME:-data/weights/torch}
OUT=${OUT:-outputs/classification}; TOK=${TOK:-outputs/tokens}; T=$TOK/vits14
PY=${PY:-python}; [ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python
M=grouping_and_splits/manifests; IM=$M/iq_image_manifest.csv; LM=$M/lidc_rebuilt_image_manifest.csv
SPL=grouping_and_splits/splits_sgkf5; REF=$TOK/iq_ref_cdf.npy
mkdir -p "$OUT" "$T"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

# 1. Tokens. IQ-OTH/NCCD with background completion (and the reference CDF and three intensity views),
#    LIDC-IDRI with background completion and histogram matching, and raw and background-only tokens for the ablation.
ext() {  # manifest root harmonize output [extra]
  [ -e "$4" ] || { log "tokens $4"; $PY src/classification/extract_tokens.py --manifest "$1" --image-root "$2" \
      --torch-home "$TH" --arch vits14 --harmonize "$3" --output "$4" "${@:5}"; }
}
mid() {  # manifest root harmonize depth output
  [ -e "$5" ] || { log "tokens $5"; $PY src/classification/extract_tokens_mid.py --manifest "$1" --image-root "$2" \
      --torch-home "$TH" --harmonize "$3" --depth "$4" --output "$5" $([ "$3" = hm ] && echo --ref-cdf $REF); }
}
ext $IM "$IQ_ROOT" bg $T/iq.npz --make-ref $REF --aug-views 3
ext $LM "$LIDC_ROOT" hm $T/lidc.npz --ref-cdf $REF
ext $IM "$IQ_ROOT" none $T/iq_raw.npz
ext $LM "$LIDC_ROOT" none $T/lidc_raw.npz
ext $LM "$LIDC_ROOT" bg $T/lidc_bg.npz
for d in 10 11; do mid $IM "$IQ_ROOT" bg $d $T/iq_d$d.npz; mid $LM "$LIDC_ROOT" hm $d $T/lidc_d$d.npz; done
mid $IM "$IQ_ROOT" none 11 $T/iq_d11_raw.npz; mid $LM "$LIDC_ROOT" none 11 $T/lidc_d11_raw.npz

# 2. Frozen-encoder models (shared head, token standardization set by --lidc-align)
FINAL="--pool attn --bag shared --witness 0.5 --patch-drop 0.5"
frozen() {  # name iq_tokens lidc_tokens align options...
  local name=$1 tiq=$2 tl=$3 al=$4; shift 4; mkdir -p $OUT/$name
  for k in 1 2 3 4 5; do
    o=$OUT/$name/split$k.json; [ -e $o ] && continue; log "$name split$k"
    $PY src/classification/train_pseudogroup_frozen.py --tokens $tiq --split-dir $SPL/split$k "$@" --lidc-align $al \
      --lidc lidc=$tl=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
  done
}
frozen cls            $T/iq.npz $T/lidc.npz global --pool cls --bag none
frozen attn_img       $T/iq.npz $T/lidc.npz global --pool attn --bag none
frozen earlier        $T/iq.npz $T/lidc.npz global --pool attn --bag sep
frozen frozen         $T/iq.npz $T/lidc.npz global $FINAL
frozen minus_pdrop    $T/iq.npz $T/lidc.npz global --pool attn --bag shared --witness 0.5
frozen minus_witness  $T/iq.npz $T/lidc.npz global --pool attn --bag shared --patch-drop 0.5
frozen minus_shared   $T/iq.npz $T/lidc.npz global --pool attn --bag sep --witness 0.5 --patch-drop 0.5
frozen minus_group    $T/iq.npz $T/lidc.npz global --pool attn --bag none --patch-drop 0.5
frozen pos_align      $T/iq.npz $T/lidc.npz pos    $FINAL
frozen rho03_pos      $T/iq.npz $T/lidc.npz pos    --pool attn --bag shared --witness 0.5 --patch-drop 0.3
frozen intensity_aug  $T/iq.npz $T/lidc.npz global $FINAL --aug-tokens $T/iq_aug1.npz $T/iq_aug2.npz $T/iq_aug3.npz
frozen noharm_cls      $T/iq_raw.npz $T/lidc_raw.npz none --pool cls --bag none
frozen noharm_attn_img $T/iq_raw.npz $T/lidc_raw.npz none --pool attn --bag none
frozen noharm_earlier  $T/iq_raw.npz $T/lidc_raw.npz none --pool attn --bag sep
frozen noharm_frozen   $T/iq_raw.npz $T/lidc_raw.npz none $FINAL

# 3. Proposed model (last block adapted) and encoder-adaptation variants
adapt() {  # name depth blocks lr l2sp seed_offset iq_tokens lidc_tokens align
  local name=$1; mkdir -p $OUT/$name
  for k in 1 2 3 4 5; do
    o=$OUT/$name/split$k.json; [ -e $o ] && continue; log "$name split$k"
    $PY src/classification/train_pseudogroup.py --tokens $7 --depth $2 --ft-blocks $3 --ft-lr $4 --l2sp $5 \
      --seed-offset $6 --torch-home "$TH" --split-dir $SPL/split$k $FINAL --lidc-align $9 \
      --lidc lidc=$8=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
  done
}
adapt proposed        11 1 5e-5 0    0 $T/iq_d11.npz $T/lidc_d11.npz global
adapt adapt_none      11 0 0    0    0 $T/iq_d11.npz $T/lidc_d11.npz global
adapt adapt_lr2e-5    11 1 2e-5 0    0 $T/iq_d11.npz $T/lidc_d11.npz global
adapt adapt_l2sp      11 1 2e-5 0.01 0 $T/iq_d11.npz $T/lidc_d11.npz global
adapt adapt_2blocks   10 2 1e-5 0    0 $T/iq_d10.npz $T/lidc_d10.npz global
adapt proposed_s345   11 1 5e-5 0    3 $T/iq_d11.npz $T/lidc_d11.npz global
adapt adapt_none_s345 11 0 0    0    3 $T/iq_d11.npz $T/lidc_d11.npz global
adapt noharm_proposed 11 1 5e-5 0    0 $T/iq_d11_raw.npz $T/lidc_d11_raw.npz none

# 4. CNN baselines on the five folds
if [ "${SKIP_CNN:-0}" != 1 ]; then
  for model in ResNet50 DenseNet201; do for k in 1 2 3 4 5; do for s in 0 1 2; do
    d=$OUT/cnn/$model/split${k}_s$s; [ -e $d/test_metrics.json ] && continue; mkdir -p $d; log "cnn $model split$k s$s"
    $PY src/classification_keras/train_baseline_cnn.py --model $model --split-dir $SPL/split$k --image-root "$IQ_ROOT" \
      --seed $s --output-dir $d > $d.log 2>&1 || log "  failed: $d.log"
  done; done; done
fi

# 5. Image statistics of the external cohort and linear probe of the harmonization steps
$PY scripts/lidc_image_stats.py --manifest $LM --image-root "$LIDC_ROOT" > $OUT/lidc_image_stats.md
{
  echo "| step | Macro-F1 (mean ± SD over folds) | predicted B / M / N | true |"; echo "|---|---|---|---|"
  $PY src/classification/probe_harmonization.py --iq-tokens $T/iq_raw.npz --lidc-tokens $T/lidc_raw.npz --lidc-manifest $LM --align none --name none
  $PY src/classification/probe_harmonization.py --iq-tokens $T/iq_raw.npz --lidc-tokens $T/lidc_raw.npz --lidc-manifest $LM --align global --name "+ token standardization"
  $PY src/classification/probe_harmonization.py --iq-tokens $T/iq.npz --lidc-tokens $T/lidc_bg.npz --lidc-manifest $LM --align global --name "+ background completion"
  $PY src/classification/probe_harmonization.py --iq-tokens $T/iq.npz --lidc-tokens $T/lidc.npz --lidc-manifest $LM --align global --name "+ histogram matching"
} > $OUT/probe.md

# 6. Summary (paired cluster bootstrap against the proposed model)
$PY scripts/summarize_classification.py --ext lidc --ref $OUT/proposed:bag \
  $(for n in cls attn_img earlier frozen minus_pdrop minus_witness minus_shared minus_group pos_align rho03_pos intensity_aug \
       noharm_cls noharm_attn_img noharm_earlier noharm_frozen adapt_none adapt_lr2e-5 adapt_l2sp adapt_2blocks noharm_proposed proposed; do
       echo $OUT/$n; done) > $OUT/summary.md
$PY scripts/summarize_classification.py --ext lidc --ref $OUT/proposed_s345:bag $OUT/adapt_none_s345 $OUT/proposed_s345 > $OUT/summary_seeds345.md
log "done: $OUT/summary.md"
