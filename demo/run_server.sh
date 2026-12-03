#!/usr/bin/env bash
# Run everything the demo website needs, on the Linux server, for Toxicity and Energy only:
#   Exp 1 (all 5 methods), a fold check against the paper, Exp 3 (AtomSD) and Exp 2 (AtomSD refining
#   each baseline) over the fine alpha grids, then pack the results to copy back.
#
# Why a separate script: the Exp 1 fold seeds depend on each dataset's position in the unsorted
# glob("*.csv") listing of ALL datasets. demo/run_exp1_subset.py loops over every dataset in that order
# and skips the ones not kept, so Toxicity and Energy keep their original seeds. Exp 2 and Exp 3 don't
# use the index: they read each fold's test indices from the Exp 1 output.
#
# Usage (from the repository root on the server):
#   bash demo/run_server.sh                       # full run
#   PILOT_ONLY=1 bash demo/run_server.sh          # Exp 1 + check + a short AtomSD timing test, then stop
#   nohup bash demo/run_server.sh > demo_server.log 2>&1 &
#
# Settings (environment variables):
#   PYTHON          Python interpreter                              (default: python)
#   DATA_DIR        folder with ALL dataset CSVs; use the same folder as the paper's run if it still exists
#                                                                   (default: ./dataset)
#   OUT_ROOT        where all outputs go; original results are not touched   (default: ./demo_runs)
#   MAX_CPU         parallel worker processes                       (default: 32)
#   REUSE_EXP1_DIR  path to the ORIGINAL results/Experiment1/results folder, if it still exists on the
#                   server. Its files for the kept datasets are copied instead of re-running Exp 1, which
#                   avoids the seed question entirely.                       (default: unset = re-run)
#   SKIP_CHECK      1 = continue even if the fold check fails      (default: 0)
#   EXP2_GRID       fine = same alpha grid as Exp 3; paper = only 50 100 150 200 300   (default: fine)
#   PILOT_ONLY      1 = stop after the timing test                 (default: 0)
set -euo pipefail

# source YOUR_CONDA_ENVIRONMENT_PATH
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-./dataset}"
OUT_ROOT="${OUT_ROOT:-./demo_runs}"
MAX_CPU="${MAX_CPU:-32}"
REUSE_EXP1_DIR="${REUSE_EXP1_DIR:-}"
SKIP_CHECK="${SKIP_CHECK:-0}"
EXP2_GRID="${EXP2_GRID:-fine}"
PILOT_ONLY="${PILOT_ONLY:-0}"

KEEP=(toxicity energy)
METHODS=(cdtree syflow sd_kl sd_mean rsd)
PAPER_ALPHAS="50 100 150 200 300"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
mkdir -p "$OUT_ROOT"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd)"
LOG_DIR="$OUT_ROOT/logs"
mkdir -p "$LOG_DIR"

# Fine alpha grids (counts of training instances; all >= 50 and all include the paper's five values).
grid_for() {
  case "$1" in
    toxicity) seq 50 5 600 ;;                                  # ~605 training rows -> 111 values
    energy)   { seq 50 10 1000; seq 1100 100 6300; } ;;        # ~6,378 training rows -> 96 + 53 = 149 values
    *) echo "No alpha grid defined for $1" >&2; exit 1 ;;
  esac | tr '\n' ' '
}

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(stamp)] $*"; }

log "Repository: $REPO_ROOT"
log "Datasets:   ${KEEP[*]} (from $DATA_DIR)"
log "Outputs:    $OUT_ROOT"
"$PYTHON" --version

# run_exp2.py / run_exp3.py read the CSVs from <root>/dataset and Exp 1 output from
# <root>/results/Experiment1/results, so give OUT_ROOT its own dataset link.
if [[ ! -e "$OUT_ROOT/dataset" ]]; then
  ln -s "$DATA_DIR" "$OUT_ROOT/dataset"
fi

# Record the dataset order this run sees (also written to exp1_manifest.json).
"$PYTHON" demo/run_exp1_subset.py --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --keep "${KEEP[@]}" --list_only

# ---------------------------------------------------------------------------------------------------
# Step 1: Experiment 1 (all 5 methods)
# ---------------------------------------------------------------------------------------------------
EXP1_OUT="$OUT_ROOT/results/Experiment1/results"
if [[ -n "$REUSE_EXP1_DIR" ]]; then
  log "Step 1: copying the original Exp 1 files for ${KEEP[*]} from $REUSE_EXP1_DIR"
  for method in "${METHODS[@]}"; do
    for sub in subgroup_ids subgroup_rules subgroup_scores; do
      mkdir -p "$EXP1_OUT/$method/$sub"
      for ds in "${KEEP[@]}"; do
        cp "$REUSE_EXP1_DIR/$method/$sub/${ds}"_cv* "$EXP1_OUT/$method/$sub/"
      done
    done
  done
  "$PYTHON" demo/check_exp1_match.py --exp1_dir "$EXP1_OUT" --data_dir "$DATA_DIR" --keep "${KEEP[@]}" --methods "${METHODS[@]}" \
    | tee "$LOG_DIR/exp1_check.log"
else
  # CDTree first: it is deterministic given the folds, so it tells us early whether the seeds match.
  log "Step 1a: Exp 1, CDTree only"
  "$PYTHON" demo/run_exp1_subset.py --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --keep "${KEEP[@]}" \
    --methods cdtree --max_cpu "$MAX_CPU" 2>&1 | tee "$LOG_DIR/exp1_cdtree.log"

  log "Step 1b: fold check (CDTree against results/Experiment1/Experiment1.csv)"
  if ! "$PYTHON" demo/check_exp1_match.py --exp1_dir "$EXP1_OUT" --data_dir "$DATA_DIR" --keep "${KEEP[@]}" --methods cdtree \
      | tee "$LOG_DIR/exp1_check_cdtree.log"; then
    if [[ "$SKIP_CHECK" != "1" ]]; then
      log "Fold check FAILED: this folder's dataset order differs from the paper's run. Stopping."
      log "Options: point DATA_DIR at the original dataset folder, pass --index_override name=index to"
      log "demo/run_exp1_subset.py, or rerun with SKIP_CHECK=1 to accept new folds."
      exit 1
    fi
    log "Fold check failed, continuing because SKIP_CHECK=1 (results will differ from Table 1)."
  fi

  log "Step 1c: Exp 1, remaining methods"
  "$PYTHON" demo/run_exp1_subset.py --data_dir "$DATA_DIR" --out_root "$OUT_ROOT" --keep "${KEEP[@]}" \
    --methods syflow sd_kl sd_mean rsd --max_cpu "$MAX_CPU" 2>&1 | tee "$LOG_DIR/exp1_baselines.log"

  log "Step 1d: check all methods (baseline differences are reported, not fatal)"
  "$PYTHON" demo/check_exp1_match.py --exp1_dir "$EXP1_OUT" --data_dir "$DATA_DIR" --keep "${KEEP[@]}" --methods "${METHODS[@]}" \
    | tee "$LOG_DIR/exp1_check_all.log" || true
fi

# ---------------------------------------------------------------------------------------------------
# Step 2: timing test for AtomSD's GAP (Exp 3 at three thresholds per dataset)
# ---------------------------------------------------------------------------------------------------
log "Step 2: timing test"
for ds in "${KEEP[@]}"; do
  start=$(date +%s)
  "$PYTHON" run_exp3.py --root_path "$OUT_ROOT" --data_name "$ds" --alphas 50 300 \
    $( [[ "$ds" == energy ]] && echo 3000 || echo 450 ) \
    --output_path "pilot_${ds}/" --max_cpu "$MAX_CPU" > "$LOG_DIR/pilot_${ds}.log" 2>&1
  end=$(date +%s)
  n=$(grid_for "$ds" | wc -w)
  log "  $ds: 3 thresholds x 3 folds took $((end - start)) s; the full grid has $n thresholds"
done
if [[ "$PILOT_ONLY" == "1" ]]; then
  log "PILOT_ONLY=1: stopping after the timing test."
  exit 0
fi

# ---------------------------------------------------------------------------------------------------
# Step 3: Experiment 3 (AtomSD over the fine grid)
# ---------------------------------------------------------------------------------------------------
for ds in "${KEEP[@]}"; do
  alphas="$(grid_for "$ds")"
  log "Step 3: Exp 3 for $ds ($(echo $alphas | wc -w) thresholds)"
  "$PYTHON" run_exp3.py --root_path "$OUT_ROOT" --data_name "$ds" --alphas $alphas \
    --output_path "demo_${ds}/" --max_cpu "$MAX_CPU" 2>&1 | tee "$LOG_DIR/exp3_${ds}.log"
done

# ---------------------------------------------------------------------------------------------------
# Step 4: Experiment 2 (AtomSD refining each baseline's subgroup)
# ---------------------------------------------------------------------------------------------------
for ds in "${KEEP[@]}"; do
  if [[ "$EXP2_GRID" == "paper" ]]; then alphas="$PAPER_ALPHAS"; else alphas="$(grid_for "$ds")"; fi
  log "Step 4: Exp 2 for $ds ($(echo $alphas | wc -w) thresholds x 4 baselines)"
  "$PYTHON" run_exp2.py --root_path "$OUT_ROOT" --data_name "$ds" --alphas $alphas \
    --output_path "demo_${ds}/" --max_cpu "$MAX_CPU" 2>&1 | tee "$LOG_DIR/exp2_${ds}.log"
done

# ---------------------------------------------------------------------------------------------------
# Step 5: pack everything the website export needs
# ---------------------------------------------------------------------------------------------------
ARCHIVE="$REPO_ROOT/demo_runs_results.tgz"
log "Step 5: packing results into $ARCHIVE"
tar -czf "$ARCHIVE" -C "$OUT_ROOT" \
  --exclude='dataset' \
  exp1_manifest.json exp1_match_report.csv logs results
log "Done. Copy $ARCHIVE back and unpack it into ./demo_runs for the export step."
