#!/usr/bin/env bash
# Submit the check of Flexure3D.simulate_verbose as one Slurm batch job.
#
# Usage (on a login node, from anywhere; takes seconds):
#   bash tools/flexure3d/euler/submit_simulate.sh [--dry-run] smoke|full
#
#   smoke   four solves with coarse meshes, 8 minutes at most
#   full    the cases of task T05, 28 minutes at most
#
# Both use 16 cores, together at most 9.6 CPU-hours.
#
# It needs a Python environment with EngiBench and scipy, by default
# ~/flexure3d/venv (set FLEXURE_VENV for another one). To make it:
#   python3 -m venv ~/flexure3d/venv
#   ~/flexure3d/venv/bin/pip install -e "$FLEXURE_ENGIBENCH_DIR" scipy
#
# Results go to $FLEXURE_SCRATCH/simulate/<mode>-<UTC time>/: results.txt first.
#
# Options:
#   --dry-run   run the checks and show the sbatch command; submit nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "submit_simulate.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=submit_simulate.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
MODE=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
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
    smoke | full)
      [[ -z "$MODE" ]] || fx_die "give one mode only"
      MODE="$1"
      shift
      ;;
    *)
      usage >&2
      fx_die "unknown argument '$1'"
      ;;
  esac
done
[[ -n "$MODE" ]] || {
  usage >&2
  fx_die "give a mode: smoke or full"
}
RANKS=16
if [[ "$MODE" == smoke ]]; then
  TIME_LIMIT=00:08:00
else
  TIME_LIMIT=00:28:00
fi

fx_load_env "$ENV_FILE" FLEXURE_ENGIBENCH_DIR FLEXURE_TO_FIXTURES_DIR FIREDRAKE_SIF FLEXURE_SCRATCH FLEXURE_STORE
for var in SBATCH_ACCOUNT SBATCH_PARTITION SBATCH_CONSTRAINT; do
  [[ -z "${!var:-}" ]] || fx_die "$var is set in your shell; sbatch would apply it to the job. Unset it (unset $var) and run this again."
done
command -v sbatch >/dev/null 2>&1 || fx_die "sbatch not found: run this on a login node"
[[ -r "$FIREDRAKE_SIF" ]] || fx_die "image $FIREDRAKE_SIF is not readable"
VENV="${FLEXURE_VENV:-$HOME/flexure3d/venv}"
[[ -x "$VENV/bin/python" ]] || fx_die "no Python environment in $VENV. Make it as described in the help text (--help)."
(cd / && "$VENV/bin/python" -c 'import scipy; from engibench.problems.flexure3d import Flexure3D') ||
  fx_die "$VENV cannot import EngiBench's Flexure3D and scipy (message above). Run the pip command of the help text again."
if [[ "$MODE" == full ]]; then
  for sample in rx-c10 tz-c05-rep2 tx-ty-tz-c10 tx-c05; do
    [[ -s "$FLEXURE_STORE/t03/$sample/row.npz" ]] || fx_die "$FLEXURE_STORE/t03/$sample/row.npz is missing: the rows of the pilot are needed"
  done
fi
echo "checks passed: environment file, image, Python environment$([[ "$MODE" == smoke ]] || echo ", pilot rows")"

RUN_DIR="$FLEXURE_SCRATCH/simulate/$MODE-$(date -u '+%Y%m%dT%H%M%SZ')"
args=(--job-name="fx3d-simulate-$MODE" --ntasks="$RANKS" --mem-per-cpu=3G --time="$TIME_LIMIT"
  --output="$RUN_DIR/job.out" --error="$RUN_DIR/job.err")
envs=(FX_MODE="$MODE" FX_RUN_DIR="$RUN_DIR" FX_RANKS="$RANKS" FX_VENV="$VENV")
printf 'command  env'
printf ' %q' "${envs[@]}" sbatch --export=ALL "${args[@]}" "$SCRIPT_DIR/simulate_job.sh"
printf '\n'
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
  exit 0
fi
mkdir -p "$RUN_DIR"
out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$SCRIPT_DIR/simulate_job.sh" 2>&1)" || fx_die "sbatch failed: $out"
echo "submitted: job ${out%%;*}"
echo "results:   $RUN_DIR/results.txt"
