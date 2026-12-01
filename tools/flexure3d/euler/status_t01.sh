#!/usr/bin/env bash
# Record the queue state of the T01 jobs (task T01).
#
# Appends one timestamped block to $FLEXURE_SCRATCH/t01/status.log and prints
# it: for every job in jobs.tsv still in the queue its state, pending reason,
# partition, expected start, time used and node; the scheduler's accounting
# line for every job (submit, eligible, start, end, state, exit code); and how
# many of your jobs and cores are running and pending in total. Read-only
# apart from the log file.
#
# Usage (on a login node, takes seconds):
#   bash tools/flexure3d/euler/status_t01.sh [--env FILE]
#
# Options:
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "status_t01.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=status_t01.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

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
    *)
      usage >&2
      fx_die "unknown argument '$1'"
      ;;
  esac
done

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH
for tool in squeue sacct; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "$tool not found: run this on a login node"
done
ROOT="$FLEXURE_SCRATCH/t01"
fx_read_jobs "$ROOT/jobs.tsv"
IDS=" ${J_JOB[*]} "
JOBLIST="$(printf '%s,' "${J_JOB[@]}")"
JOBLIST="${JOBLIST%,}"
ME="$(id -un)"

block() {
  local fields
  printf '=== %s  status_t01.sh, %d job(s) in jobs.tsv\n' "$(fx_now)" "${#J_JOB[@]}"
  printf -- '-- queue: our jobs still in the queue\n'
  printf 'JOBID|NAME|STATE|REASON|PARTITION|SUBMIT|START_OR_EXPECTED|TIME_USED|TIME_LIMIT|CPUS|NODES|NODELIST\n'
  { squeue -h -u "$ME" -o '%A|%j|%T|%r|%P|%V|%S|%M|%l|%C|%D|%N' 2>&1 || true; } | while IFS= read -r line; do
    if [[ "$IDS" == *" ${line%%|*} "* ]]; then
      printf '%s\n' "$line"
    fi
  done
  printf -- '-- accounting (sacct, one line per job)\n'
  fields="$(fx_sacct_fields JobID JobName State Reason Partition Submit Eligible Start End Elapsed Timelimit AllocCPUS NodeList ExitCode Restarts)"
  sacct -X -P -j "$JOBLIST" --format="$fields" 2>&1 || true
  printf -- '-- all my jobs: running / pending\n'
  { squeue -h -u "$ME" -t RUNNING -o '%C' 2>/dev/null || true; } | awk '{ n++; c += $1 } END { printf "running: %d job(s), %d core(s)\n", n, c }'
  { squeue -h -u "$ME" -t PENDING -o '%C %r' 2>/dev/null || true; } |
    awk '{ n++; c += $1; r[$2]++ } END { printf "pending: %d job(s), %d core(s)", n, c; for (k in r) printf "; %s: %d", k, r[k]; printf "\n" }'
  printf '\n'
}

mkdir -p "$ROOT"
block | tee -a "$ROOT/status.log"
printf 'appended to %s\n' "$ROOT/status.log"
