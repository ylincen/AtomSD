#!/usr/bin/env bash
# Run only Experiment 2 (AtomSD refining each baseline's subgroups) for one dataset over the demo's fine
# alpha grid, e.g. on a server. Exp 2 needs the dataset CSV and that dataset's Exp 1 output
# (subgroup_ids/ and subgroup_rules/ of all 5 methods); it does not need Exp 3.
#
# Usage, from the repository root (bash, not zsh):
#   bash demo/run_exp2_only.sh energy            # uses MAX_CPU (default 32)
#   CONDA_ENV=myenv MAX_CPU=120 nohup bash demo/run_exp2_only.sh energy > exp2_energy.out 2>&1 &
#   (CONDA_ENV may also be a full path to the environment; or set PYTHON to an interpreter instead.)
#
# Expects:  ./demo_runs/results/Experiment1/results/<method>/{subgroup_ids,subgroup_rules}/<dataset>_cv*
#           ./dataset/<dataset>.csv
# Writes:   ./demo_runs/results/Experiment2/demo_<dataset>/results/   (packed at the end)
set -euo pipefail

DS="${1:?dataset name, e.g. energy}"
MAX_CPU="${MAX_CPU:-32}"

# Optional: activate a conda environment first. CONDA_ENV is an environment name or a full path
# (e.g. /path/to/miniconda/envs/myenv); CONDA_BASE is found from that path or from `conda info --base`.
CONDA_ENV="${CONDA_ENV:-}"
if [[ -n "$CONDA_ENV" ]]; then
  if [[ -d "$CONDA_ENV" ]]; then
    CONDA_BASE="${CONDA_BASE:-$(cd "$CONDA_ENV/../.." && pwd)}"
  else
    CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
  fi
  set +u  # conda's activation scripts read unset variables
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  set -u
fi
PYTHON="${PYTHON:-python}"
echo "Using $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
# One BLAS thread per worker process: run_exp2.py starts MAX_CPU processes itself.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
OUT_ROOT="$REPO_ROOT/demo_runs"

case "$DS" in
  toxicity) ALPHAS="$(seq 50 5 600 | tr '\n' ' ')" ;;
  energy)   ALPHAS="$( { seq 50 10 1000; seq 1100 100 6300; } | tr '\n' ' ')" ;;
  *) echo "No alpha grid defined for $DS" >&2; exit 1 ;;
esac

# Inputs present?
[[ -f "dataset/$DS.csv" ]] || { echo "Missing dataset/$DS.csv" >&2; exit 1; }
for m in cdtree syflow sd_kl sd_mean rsd; do
  n=$(ls "$OUT_ROOT/results/Experiment1/results/$m/subgroup_ids/${DS}_cv"* 2>/dev/null | wc -l)
  [[ "$n" -eq 3 ]] || { echo "Expected 3 Exp 1 files for $m/$DS, found $n" >&2; exit 1; }
done
[[ -e "$OUT_ROOT/dataset" ]] || ln -s "$REPO_ROOT/dataset" "$OUT_ROOT/dataset"

echo "[$(date '+%F %T')] Exp 2 for $DS: $(echo $ALPHAS | wc -w) thresholds x 4 baselines, MAX_CPU=$MAX_CPU"
"$PYTHON" -u run_exp2.py --root_path "$OUT_ROOT" --data_name "$DS" --alphas $ALPHAS \
  --output_path "demo_${DS}/" --max_cpu "$MAX_CPU"

RES="$OUT_ROOT/results/Experiment2/demo_${DS}/results"
n_aux=$(ls "$RES/subgroup_aux" | wc -l)
echo "[$(date '+%F %T')] Done: $n_aux aux files (expected $(( $(echo $ALPHAS | wc -w) * 4 )))."
ARCHIVE="$REPO_ROOT/exp2_${DS}_results.tgz"
tar -czf "$ARCHIVE" -C "$OUT_ROOT" "results/Experiment2/demo_${DS}"
echo "Packed $ARCHIVE. Copy it back and run: tar -xzf exp2_${DS}_results.tgz -C demo_runs"
