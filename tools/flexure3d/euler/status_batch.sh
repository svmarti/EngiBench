#!/usr/bin/env bash
# Show and record the state of a batch submitted with submit_batch.sh.
#
# Prints, and appends to $FLEXURE_SCRATCH/<batch>/status.log: for every task
# still in the queue its state, pending reason, partition, expected start, time
# used and node; the scheduler's accounting line for every task; for every
# sample how many cycles it has and how its latest start ended (outcome.txt);
# how many rows are in the store and how many CPU-hours the batch has used so far;
# and how many of your jobs and cores are running and pending in total.
# Read-only apart from the log file.
#
# Usage (on a login node, takes seconds):
#   bash tools/flexure3d/euler/status_batch.sh [--env FILE] BATCH
#
# BATCH is the name in the batch file, for example t03.
#
# Options:
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "status_batch.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=status_batch.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

BATCH=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      [[ $# -ge 2 && -n "$2" ]] || fx_die "--env needs a file name"
      ENV_FILE="$2"
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      usage >&2
      fx_die "unknown option '$1'"
      ;;
    *)
      [[ -z "$BATCH" ]] || fx_die "give one batch name only"
      BATCH="$1"
      shift
      ;;
  esac
done
[[ -n "$BATCH" ]] || {
  usage >&2
  fx_die "give a batch name, for example t03"
}

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH FLEXURE_STORE
for tool in squeue sacct; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "$tool not found: run this on a login node"
done
fx_batch_root "$BATCH"
fx_read_jobs "$ROOT/jobs.tsv"
IDS=" ${J_JOB[*]} "
JOBLIST="$(printf '%s\n' "${J_JOB[@]%%_*}" | sort -u | paste -sd, -)"
ME="$(id -un)"

# samples: the sample ids and folders, each once.
samples() {
  local i seen=" "
  for i in "${!J_ID[@]}"; do
    if [[ "$seen" != *" ${J_ID[$i]} "* ]]; then
      seen+="${J_ID[$i]} "
      printf '%s\t%s\n' "${J_ID[$i]}" "${J_RUNDIR[$i]}"
    fi
  done
}

block() {
  local fields id dir cycles outcome row n=0 rows=0
  printf '=== %s  status_batch.sh %s, %d task(s) in jobs.tsv\n' "$(fx_now)" "$BATCH" "${#J_JOB[@]}"
  printf -- '-- queue: tasks of this batch still in the queue\n'
  printf 'JOBID|NAME|STATE|REASON|PARTITION|SUBMIT|START_OR_EXPECTED|TIME_USED|TIME_LIMIT|CPUS|NODES|NODELIST\n'
  { squeue -h -r -u "$ME" -o '%i|%j|%T|%r|%P|%V|%S|%M|%l|%C|%D|%N' 2>&1 || true; } | while IFS= read -r line; do
    if [[ "$IDS" == *" ${line%%|*} "* ]]; then
      printf '%s\n' "$line"
    fi
  done
  printf -- '-- accounting (sacct, one line per task)\n'
  fields="$(fx_sacct_fields JobID JobName State Reason Partition Submit Eligible Start End Elapsed Timelimit AllocCPUS NodeList ExitCode Restarts)"
  sacct -X -P -j "$JOBLIST" --format="$fields" 2>&1 || true
  printf -- '-- samples: cycles recorded, row in the store, outcome of the latest start\n'
  while IFS=$'\t' read -r id dir; do
    if [[ "$id" == *.reeval ]]; then
      cycles="-"
      row="-"
      outcome="$dir/reeval/outcome.txt"
    else
      cycles="$({ find "$dir/run" -maxdepth 1 -name 'cycle_*.npz' 2>/dev/null || true; } | wc -l)"
      row="no"
      n=$((n + 1))
      if [[ -s "$STORE/$id/row.json" ]]; then
        row="yes"
        rows=$((rows + 1))
      fi
      outcome="$dir/outcome.txt"
    fi
    if [[ -f "$outcome" ]]; then
      outcome="$(tr '\t' ' ' <"$outcome")"
    else
      outcome="not started"
    fi
    printf '%-18s %3s cycles  row %-3s  %s\n' "$id" "$cycles" "$row" "$outcome"
  done < <(samples)
  printf -- '-- batch so far\n'
  { sacct -X -n -P --duplicates -j "$JOBLIST" --format=CPUTimeRAW 2>/dev/null || true; } |
    awk -v rows="$rows" -v n="$n" '{ s += $1 } END { printf "rows in the store: %d of %d submitted sample(s); CPU-hours used: %.1f\n", rows, n, s / 3600 }'
  printf -- '-- all my jobs: running / pending\n'
  { squeue -h -r -u "$ME" -t RUNNING -o '%C' 2>/dev/null || true; } | awk '{ n++; c += $1 } END { printf "running: %d job(s), %d core(s)\n", n, c }'
  { squeue -h -r -u "$ME" -t PENDING -o '%C %r' 2>/dev/null || true; } |
    awk '{ n++; c += $1; r[$2]++ } END { printf "pending: %d job(s), %d core(s)", n, c; for (k in r) printf "; %s: %d", k, r[k]; printf "\n" }'
  printf '\n'
}

block | tee -a "$ROOT/status.log"
printf 'appended to %s\n' "$ROOT/status.log"
