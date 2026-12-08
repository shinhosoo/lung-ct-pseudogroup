#!/usr/bin/env bash
# Analyses of the inverted Normal-vs-lesion ranking on LIDC-IDRI, reported in the appendix of the paper.
# Requires the outputs of run_classification.sh and
# run_comparisons.sh. Each step skips outputs that already exist. Run from the repository root:
#
#   bash scripts/run_external_analysis.sh
#
# Steps
#   1  global slice descriptors vs lesion score            scripts/analysis/diagnose_normal_inversion.py
#   2  thickness-stratified AUCs                            scripts/analysis/thickness_stratified_eval.py
#   3  threshold-free sub-task AUCs with case bootstrap     scripts/analysis/subtask_auc_bootstrap.py
#   4  linear probes on frozen features                     scripts/analysis/probe_external_failure.py
#   5  equal-prior correction of the external predictions   scripts/analysis/posthoc_label_shift.py
#   6  external evaluation without token standardization (models retrained identically, --lidc-align none)
#   7  histogram matching per cohort or omitted (proposed model retrained identically, extra external token sets)
set -uo pipefail
LIDC_ROOT=${LIDC_ROOT:-data/LIDC-IDRI-rebuilt}
TH=${TORCH_HOME:-data/weights/torch}
OUT=${OUT:-outputs/classification}; TOK=${TOK:-outputs/tokens}; T=$TOK/vits14; A=${ANALYSIS:-outputs/analysis}
PY=${PY:-python}; [ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python
M=grouping_and_splits/manifests; LM=$M/lidc_rebuilt_image_manifest.csv; SPL=grouping_and_splits/splits_sgkf5; REF=$TOK/iq_ref_cdf.npy
FINAL="--pool attn --bag shared --witness 0.5 --patch-drop 0.5"
P=$OUT/proposed; MIL=$OUT/mil
mkdir -p $A
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$A/run.log"; }
for f in $P/split5.json $OUT/frozen/split5.json $MIL/clam_group/split5.json $T/iq_d11.npz $T/lidc_d11.npz; do
  [ -e $f ] || { log "missing $f (run run_classification.sh and run_comparisons.sh first)"; exit 1; }; done
AN="--torch-home $TH"
log "1-4 diagnosis, thickness, sub-task AUCs, probes"
$PY scripts/analysis/diagnose_normal_inversion.py --runs $P $MIL/clam_group $MIL/dsmil_patch --ext lidc --lidc-root "$LIDC_ROOT" > $A/diagnose_normal_inversion.md
$PY scripts/analysis/thickness_stratified_eval.py $P $MIL/clam_group $MIL/abmil_group $MIL/dsmil_patch $OUT/frozen > $A/thickness_stratified.md
$PY scripts/analysis/subtask_auc_bootstrap.py --ref $P $OUT/frozen $MIL/abmil_group $MIL/clam_group $MIL/dsmil_patch $MIL/transmil_group > $A/subtask_auc.md
$PY scripts/analysis/probe_external_failure.py $AN --iq-tokens $T/iq_d11.npz --lidc-tokens $T/lidc_d11.npz > $A/probe_external_failure.md
log "5 equal-prior correction"
RUNS="$P $OUT/frozen $MIL/clam_group $MIL/abmil_group $MIL/dsmil_patch $MIL/transmil_group"
$PY scripts/analysis/posthoc_label_shift.py --ext lidc --method uniform --out-root $A/labelshift $RUNS
$PY scripts/summarize_classification.py --ext lidc $A/labelshift/*_uniform > $A/summary_equal_priors.md
log "6 without token standardization"
mkdir -p $A/align_none/proposed
for k in 1 2 3 4 5; do
  o=$A/align_none/proposed/split$k.json; [ -e $o ] && continue; log "align_none proposed split$k"
  $PY src/classification/train_pseudogroup.py --tokens $T/iq_d11.npz --depth 11 --ft-blocks 1 --ft-lr 5e-5 --l2sp 0 \
    --seed-offset 0 --torch-home "$TH" --split-dir $SPL/split$k $FINAL --lidc-align none \
    --lidc lidc=$T/lidc_d11.npz=$LM --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
done
for spec in "clam_group|clam|group|--patch-drop 0.5" "abmil_group|abmil|group|--patch-drop 0.5" "dsmil_patch|dsmil|patch|"; do
  IFS='|' read name agg level extra <<< "$spec"; mkdir -p $A/align_none/$name
  for k in 1 2 3 4 5; do
    o=$A/align_none/$name/split$k.json; [ -e $o ] && continue; log "align_none $name split$k"
    $PY src/classification/train_mil_baselines.py --agg $agg --level $level $extra --tokens $T/iq.npz \
      --split-dir $SPL/split$k --lidc-align none --lidc lidc=$T/lidc.npz=$LM --output $o > ${o%.json}.log 2>&1 \
      || log "  failed: ${o%.json}.log"
  done
done
$PY scripts/summarize_classification.py --ext lidc --ref $A/align_none/proposed:bag $A/align_none/proposed \
  $A/align_none/clam_group $A/align_none/abmil_group $A/align_none/dsmil_patch > $A/summary_align_none.md
log "7 histogram matching per cohort or omitted"
[ -e $T/lidc_d11_hmc.npz ] || $PY src/classification/extract_tokens_mid_hmc.py --manifest $LM --image-root "$LIDC_ROOT" \
  --torch-home "$TH" --harmonize hmc --ref-cdf $REF --depth 11 --output $T/lidc_d11_hmc.npz
[ -e $T/lidc_d11_bg.npz ] || $PY src/classification/extract_tokens_mid.py --manifest $LM --image-root "$LIDC_ROOT" \
  --torch-home "$TH" --harmonize bg --depth 11 --output $T/lidc_d11_bg.npz
mkdir -p $A/hm_variants
for k in 1 2 3 4 5; do
  o=$A/hm_variants/split$k.json; [ -e $o ] && continue; log "hm_variants split$k"
  $PY src/classification/train_pseudogroup.py --tokens $T/iq_d11.npz --depth 11 --ft-blocks 1 --ft-lr 5e-5 --l2sp 0 \
    --seed-offset 0 --torch-home "$TH" --split-dir $SPL/split$k $FINAL --lidc-align global \
    --lidc lidc=$T/lidc_d11.npz=$LM --lidc lidc_hmc=$T/lidc_d11_hmc.npz=$LM --lidc lidc_bg=$T/lidc_d11_bg.npz=$LM \
    --output $o > ${o%.json}.log 2>&1 || log "  failed: ${o%.json}.log"
done
for e in lidc lidc_hmc lidc_bg; do $PY scripts/summarize_classification.py --ext $e $A/hm_variants > $A/summary_hm_$e.md; done
log done
