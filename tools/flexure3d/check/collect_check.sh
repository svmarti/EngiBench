#!/usr/bin/env bash
# Collect the results of a check job (submit_check.sh) into one archive.
#
# Usage (on a login node, after the job has ended; takes seconds):
#   bash tools/flexure3d/check/collect_check.sh [options] [RUN_DIR]
#
# RUN_DIR is the job's folder below $FLEXURE_SCRATCH/check/ (default: the newest one). The script
# writes the scheduler's final accounting of the job into it (sacct_final.txt: state, exit code,
# start, end, elapsed and CPU time, peak memory, node), and packs its small files with
# pack_small.sh. The clone and the Python environment of the mode branch lie outside RUN_DIR and
# are not packed.
#
# Options:
#   --out FILE  archive to write (default: ~/<name of RUN_DIR>.tar.gz); must not exist
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "collect_check.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=collect_check.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../euler/common.sh
source "$SCRIPT_DIR/../euler/common.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

OUT=""
RUN_DIR=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      [[ $# -ge 2 && -n "$2" ]] || fx_die "--out needs a file name"
      OUT="$2"
      shift 2
      ;;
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
      [[ -z "$RUN_DIR" ]] || fx_die "give one folder only"
      RUN_DIR="$1"
      shift
      ;;
  esac
done

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH
if [[ -z "$RUN_DIR" ]]; then
  RUN_DIR="$(find "$FLEXURE_SCRATCH/check" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)"
  [[ -n "$RUN_DIR" ]] || fx_die "no folder below $FLEXURE_SCRATCH/check"
fi
[[ -d "$RUN_DIR" ]] || fx_die "$RUN_DIR is not a folder"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"
OUT="${OUT:-$HOME/$(basename "$RUN_DIR").tar.gz}"
echo "folder:  $RUN_DIR"

if [[ -s "$RUN_DIR/job_id.txt" ]]; then
  job="$(head -n 1 "$RUN_DIR/job_id.txt")"
  [[ "$job" =~ ^[0-9]+$ ]] || fx_die "$RUN_DIR/job_id.txt does not hold a job id"
  if [[ -n "$(squeue -h -j "$job" 2>/dev/null || true)" ]]; then
    fx_die "job $job is still in the queue; collect it when it has ended"
  fi
  sacct -P --duplicates -j "$job" \
    --format=JobID,JobName,State,ExitCode,Submit,Start,End,ElapsedRaw,AllocCPUS,CPUTimeRAW,MaxRSS,ReqMem,Timelimit,NodeList \
    >"$RUN_DIR/sacct_final.txt" || fx_die "sacct failed for job $job"
  echo "job:     $job, $(awk -F'|' 'NR == 2 { print $3 ", exit " $4 ", " $8 " s on " $9 " cores" }' "$RUN_DIR/sacct_final.txt")"
else
  fx_warn "$RUN_DIR has no job_id.txt (submitted before it was written); the accounting is not collected"
fi
bash "$SCRIPT_DIR/../euler/pack_small.sh" "$OUT" "$RUN_DIR"
