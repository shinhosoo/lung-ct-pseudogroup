#!/usr/bin/env bash
# Build the LIDC-IDRI external cohort from the public data
# (see src/lidc_cohort/plan_lidc_cohort.py). Run from the repository root on a machine with internet:
#   bash scripts/rebuild_lidc_cohort.sh
# Downloads only the planned 57 series (about 5-10 GB) and writes data/LIDC-IDRI-rebuilt/.
set -euo pipefail
PY=${PY:-python}; [ -x .venv/bin/python ] && PY=.venv/bin/python
$PY -m pip install -r requirements-lidc.txt
mkdir -p outputs/lidc_cohort
$PY src/lidc_cohort/plan_lidc_cohort.py --output outputs/lidc_cohort/plan.csv "$@"
$PY src/lidc_cohort/build_lidc_cohort.py --plan outputs/lidc_cohort/plan.csv \
  --dicom-dir data/lidc_dicom --output-dir data/LIDC-IDRI-rebuilt
echo
echo "Rebuilt cohort: data/LIDC-IDRI-rebuilt (plan: outputs/lidc_cohort/plan.csv)"
echo "The slice list of the cohort used in the paper is grouping_and_splits/lidc_rebuilt/plan.csv."
