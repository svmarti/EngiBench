#!/usr/bin/env bash
# Submit the check of Flexure3D (simulate_batch, optimize) as one Slurm batch job.
#
# Usage (on a login node, from anywhere; takes seconds, or minutes for branch):
#   bash tools/flexure3d/check/submit_check.sh [--dry-run] smoke|full
#   bash tools/flexure3d/check/submit_check.sh [--dry-run] branch --branch NAME
#
#   smoke   coarse meshes, 12 minutes at most, 16 cores
#   full    the cases of task T07, 110 minutes at most, 16 cores
#   branch  task T09: the branch NAME of the pull request, cloned afresh from the origin of
#           FLEXURE_ENGIBENCH_DIR and installed into a new Python environment, without the
#           tools. The job checks where EngiBench comes from, simulates and optimises on coarse
#           meshes, and runs the slow tests of that clone: 30 minutes at most, 4 cores
#
# smoke and full use the Python environment with EngiBench and the dependencies of all its
# problems, which the shared tests import, by default ~/flexure3d/venv (set FLEXURE_VENV for
# another one):
#   ~/flexure3d/venv/bin/python -m pip install -e "$FLEXURE_ENGIBENCH_DIR[all,testing]"
# branch makes its own environment with python3 -m venv --without-pip, and installs the clone
# into it with the pip of that environment (pip --python, which needs pip 22.3 or later).
# For full and branch the script first downloads the dataset of the problem into the cache of
# Hugging Face, because the compute nodes have no internet.
#
# The job does not use the clone of TO_fixtures, and its name does not start with fx3d-, so
# submit_batch.sh does not wait for it.
#
# Results go to $FLEXURE_SCRATCH/check/<mode>-<UTC time>/: results.txt first, and job_id.txt.
# For branch the clone and the environment go to $FLEXURE_SCRATCH/check-env/<UTC time>/ (EngiBench/,
# venv/), and install.log to the results. collect_check.sh packs the results.
#
# Options:
#   --branch NAME  the branch to check (branch only)
#   --dry-run      run the checks and show the sbatch command; submit nothing. For branch it
#                  checks that the branch exists, and clones and installs nothing
#   --env FILE     environment file (default: $FLEXURE_ENV_FILE if set, else
#                  ~/.config/flexure3d/euler_env)
#   -h, --help     this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "submit_check.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=submit_check.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../euler/common.sh
source "$SCRIPT_DIR/../euler/common.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
MODE=""
BRANCH=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --branch)
      [[ $# -ge 2 && -n "$2" ]] || fx_die "--branch needs a name"
      BRANCH="$2"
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
    smoke | full | branch)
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
  fx_die "give a mode: smoke, full or branch"
}
if [[ "$MODE" == branch ]]; then
  [[ -n "$BRANCH" ]] || fx_die "branch needs --branch NAME"
  [[ "$BRANCH" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ ]] || fx_die "'$BRANCH' is not a branch name"
else
  [[ -z "$BRANCH" ]] || fx_die "--branch is for the mode branch only"
fi
RANKS=16
MEM=3G
case "$MODE" in
  smoke) TIME_LIMIT=00:12:00 ;;
  full) TIME_LIMIT=01:50:00 ;;
  branch)
    TIME_LIMIT=00:30:00
    RANKS=4
    MEM=4G
    ;;
esac

fx_load_env "$ENV_FILE" FLEXURE_ENGIBENCH_DIR FIREDRAKE_SIF FLEXURE_SCRATCH FLEXURE_STORE
for var in SBATCH_ACCOUNT SBATCH_PARTITION SBATCH_CONSTRAINT; do
  [[ -z "${!var:-}" ]] || fx_die "$var is set in your shell; sbatch would apply it to the job. Unset it (unset $var) and run this again."
done
command -v sbatch >/dev/null 2>&1 || fx_die "sbatch not found: run this on a login node"
[[ -r "$FIREDRAKE_SIF" ]] || fx_die "image $FIREDRAKE_SIF is not readable"
OLD_VENV="${FLEXURE_VENV:-$HOME/flexure3d/venv}"
[[ -x "$OLD_VENV/bin/python" ]] || fx_die "no Python environment in $OLD_VENV"
unset FLEXURE_TO_FIXTURES_DIR
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
RUN_DIR="$FLEXURE_SCRATCH/check/$MODE-$STAMP"

if [[ "$MODE" == branch ]]; then
  ORIGIN="$(git -C "$FLEXURE_ENGIBENCH_DIR" remote get-url origin)" || fx_die "$FLEXURE_ENGIBENCH_DIR has no remote origin"
  git ls-remote --exit-code --heads "$ORIGIN" "refs/heads/$BRANCH" >/dev/null ||
    fx_die "the branch $BRANCH is not on $ORIGIN (or the remote cannot be reached)"
  pip_version="$("$OLD_VENV/bin/python" -m pip --version 2>/dev/null | awk '{print $2}')" ||
    fx_die "$OLD_VENV has no pip"
  [[ "$(printf '%s\n' 22.3 "$pip_version" | sort -V | head -n 1)" == 22.3 ]] ||
    fx_die "the pip of $OLD_VENV is $pip_version; pip --python needs 22.3 or later ($OLD_VENV/bin/python -m pip install -U pip)"
  command -v python3 >/dev/null 2>&1 || fx_die "python3 not found"
  CHECKOUT="$FLEXURE_SCRATCH/check-env/$STAMP/EngiBench"
  VENV="$FLEXURE_SCRATCH/check-env/$STAMP/venv"
  echo "branch:   $BRANCH on $ORIGIN"
  echo "checkout: $CHECKOUT"
  echo "python:   $VENV (new, $(python3 --version 2>&1)), installed with pip $pip_version"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$RUN_DIR" "$(dirname "$CHECKOUT")"
    echo "cloning and installing; this takes a few minutes. The log is $RUN_DIR/install.log"
    {
      git clone --quiet --depth 1 --branch "$BRANCH" "$ORIGIN" "$CHECKOUT"
      git -C "$CHECKOUT" log -1 --format='commit %H %s'
      python3 -m venv --without-pip "$VENV"
      "$OLD_VENV/bin/python" -m pip --python "$VENV/bin/python" install --no-input --progress-bar off "${CHECKOUT}[all,testing]"
      "$OLD_VENV/bin/python" -m pip --python "$VENV/bin/python" list
    } >"$RUN_DIR/install.log" 2>&1 || fx_die "cloning or installing failed; see $RUN_DIR/install.log"
    echo "installed: $(head -n 1 "$RUN_DIR/install.log")"
    [[ ! -e "$CHECKOUT/tools" ]] || fx_die "the branch $BRANCH has a folder tools; it is not the branch of the pull request"
  fi
else
  VENV="$OLD_VENV"
fi

checked="environment file, image, Python environment"
if [[ "$DRY_RUN" -eq 0 || "$MODE" != branch ]]; then
  (cd / && "$VENV/bin/python" -W ignore -c 'import pytest, engibench.utils.all_problems; from engibench.problems.flexure3d.model.source import version; print("flexure_to in the package:", version())') ||
    fx_die "$VENV cannot import pytest or EngiBench (message above). Run the pip command of the help text (--help)."
fi
if [[ "$MODE" == full ]]; then
  for sample in t03/rx-c10 t03/tz-c05-rep2 t03/tx-ty-tz-c10; do
    [[ -s "$FLEXURE_STORE/$sample/row.npz" ]] || fx_die "$FLEXURE_STORE/$sample/row.npz is missing: the rows of the pilot are needed"
  done
  [[ "$(find "$FLEXURE_STORE/block001" -mindepth 2 -maxdepth 2 -name row.npz 2>/dev/null | wc -l)" -ge 20 ]] ||
    fx_die "$FLEXURE_STORE/block001 has fewer than 20 rows"
  checked+=", stored rows"
fi
if [[ "$MODE" != smoke && ! ("$MODE" == branch && "$DRY_RUN" -eq 1) ]]; then
  (cd / && "$VENV/bin/python" -W ignore -c 'from engibench.problems.flexure3d import Flexure3D; print("dataset:", {k: len(v) for k, v in Flexure3D().dataset.items()})') ||
    fx_die "the dataset could not be downloaded (message above)"
  checked+=", dataset"
fi
if [[ "$MODE" == branch && "$DRY_RUN" -eq 0 ]]; then
  (cd / && "$VENV/bin/python" -c 'import engibench, sys; assert engibench.__file__.startswith(sys.prefix), engibench.__file__; print("engibench from", engibench.__file__)') ||
    fx_die "the new environment does not use its own EngiBench (message above)"
  checked+=", EngiBench from the new environment"
fi
echo "checks passed: $checked"

args=(--job-name="flexure-check-$MODE" --ntasks="$RANKS" --mem-per-cpu="$MEM" --time="$TIME_LIMIT"
  --output="$RUN_DIR/job.out" --error="$RUN_DIR/job.err")
envs=(FX_MODE="$MODE" FX_RUN_DIR="$RUN_DIR" FX_RANKS="$RANKS" FX_VENV="$VENV")
[[ "$MODE" != branch ]] || envs+=(FX_CHECKOUT="$CHECKOUT")
printf 'command  env'
printf ' %q' "${envs[@]}" sbatch --export=ALL "${args[@]}" "$SCRIPT_DIR/check_job.sh"
printf '\n'
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
  exit 0
fi
mkdir -p "$RUN_DIR"
out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$SCRIPT_DIR/check_job.sh" 2>&1)" || fx_die "sbatch failed: $out"
printf '%s\n' "${out%%;*}" >"$RUN_DIR/job_id.txt"
echo "submitted: job ${out%%;*}"
echo "results:   $RUN_DIR/results.txt"
