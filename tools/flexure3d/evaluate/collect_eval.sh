#!/usr/bin/env bash
# Collect the results of simulated designs: accounting, permanent storage, one archive.
#
# Usage (on a login node, from anywhere; takes seconds to a minute):
#   bash tools/flexure3d/evaluate/collect_eval.sh [--dry-run] NAME...
#
# NAME is the name of a file that submit_eval.sh got, without .npz. For every NAME the script
#   - asks the scheduler for the final accounting of its jobs (sacct.txt);
#   - copies the folder from $FLEXURE_SCRATCH/evaluate, which is purged after 15 days, to
#     $FLEXURE_STORE/evaluate (without the designs, which are in the file that you have);
# and packs the results of all of them into $HOME/t08_results.tar.gz.
#
# Options:
#   --out FILE  another name for the archive
#   --dry-run   show what would be collected; write nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "collect_eval.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

# shellcheck disable=SC2034 # used by common.sh
FX_SCRIPT=collect_eval.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../euler/common.sh
source "$SCRIPT_DIR/../euler/common.sh"

usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
OUT="$HOME/t08_results.tar.gz"
NAMES=()
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --env | --out)
      [[ $# -ge 2 && -n "$2" ]] || fx_die "$1 needs a file name"
      if [[ "$1" == --env ]]; then ENV_FILE="$2"; else OUT="$2"; fi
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
      [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || fx_die "'$1' is not a name. Give the name of the file without .npz."
      NAMES+=("$1")
      shift
      ;;
  esac
done
[[ ${#NAMES[@]} -gt 0 ]] || {
  usage >&2
  fx_die "give at least one name"
}

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH FLEXURE_STORE
for tool in sacct squeue; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "$tool not found: run this on a login node"
done
[[ ! -e "$OUT" ]] || fx_die "$OUT exists already. Remove it (rm $OUT) or pass --out with another name."
FIELDS="$(fx_sacct_fields JobID JobName Partition State ExitCode Submit Start End Elapsed ElapsedRaw Timelimit \
  AllocCPUS NNodes NodeList TotalCPU CPUTimeRAW MaxRSS ReqMem)"
[[ -n "$FIELDS" ]] || fx_die "sacct --helpformat returned no fields"

folders=()
for name in "${NAMES[@]}"; do
  dir="$FLEXURE_SCRATCH/evaluate/$name"
  [[ -s "$dir/jobs.txt" ]] || fx_die "$dir/jobs.txt not found: no job was submitted for $name"
  mapfile -t jobs <"$dir/jobs.txt"
  queued="$(fx_queued "${jobs[@]}" | tr '\n' ' ')" || fx_die "the queue cannot be read; try again"
  [[ -z "$queued" ]] || fx_die "$name is not finished: job $queued is in the queue"
  printf '%s: %s results, jobs %s\n' "$name" "$(find "$dir" -maxdepth 1 -name 'design-*.json' | wc -l)" "${jobs[*]}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    continue
  fi
  ids="$(
    IFS=,
    printf '%s' "${jobs[*]}"
  )"
  sacct -P --duplicates -j "$ids" --format="$FIELDS" >"$dir/sacct.txt" 2>&1 || fx_warn "sacct failed; see $dir/sacct.txt"
  store="$FLEXURE_STORE/evaluate/$name"
  mkdir -p "$store"
  find "$dir" -maxdepth 1 -type f ! -name designs.npz -exec cp -p {} "$store/" \;
  folders+=("$store")
done
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was written. The archive would be $OUT"
  exit 0
fi
bash "$SCRIPT_DIR/../euler/pack_small.sh" "$OUT" "${folders[@]}"
