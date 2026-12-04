#!/usr/bin/env bash
# Simulate a file of designs with Flexure3D.simulate_batch, as one Slurm batch job.
#
# Usage (on a login node, from anywhere; takes seconds):
#   bash tools/flexure3d/evaluate/submit_eval.sh [--dry-run] DESIGNS.npz
#
# The job uses 16 cores: four containers with four ranks each. Its time limit follows from the
# number of designs (15 s for each, and 15 minutes), and is at least 25 minutes.
#
# The results go to $FLEXURE_SCRATCH/evaluate/<name of the file without .npz>/: results.txt first.
# If the job ends early, submit the same file again: designs with a result are left out. A file
# with the same name and another content is refused, so every round needs a name of its own.
#
# It needs a Python environment with EngiBench and scipy, by default ~/flexure3d/venv (set
# FLEXURE_VENV for another one). The job's name does not start with fx3d-, so the scripts for the
# dataset do not wait for it, and it changes nothing that they use.
#
# Options:
#   --dry-run   run the checks and show the sbatch command; submit nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "submit_eval.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=submit_eval.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../euler/common.sh
source "$SCRIPT_DIR/../euler/common.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
DESIGNS=""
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
    -*)
      usage >&2
      fx_die "unknown option '$1'"
      ;;
    *)
      [[ -z "$DESIGNS" ]] || fx_die "give one file only"
      DESIGNS="$1"
      shift
      ;;
  esac
done
[[ -n "$DESIGNS" ]] || {
  usage >&2
  fx_die "give the file with the designs"
}
[[ -s "$DESIGNS" ]] || fx_die "$DESIGNS does not exist or is empty"
NAME="$(basename "$DESIGNS" .npz)"
[[ "$DESIGNS" == *.npz && "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] ||
  fx_die "the file name must end in .npz and may otherwise have only letters, digits, - and _"
WORKERS=4
RANKS=4

fx_load_env "$ENV_FILE" FLEXURE_ENGIBENCH_DIR FIREDRAKE_SIF FLEXURE_SCRATCH FLEXURE_STORE
for var in SBATCH_ACCOUNT SBATCH_PARTITION SBATCH_CONSTRAINT; do
  [[ -z "${!var:-}" ]] || fx_die "$var is set in your shell; sbatch would apply it to the job. Unset it (unset $var) and run this again."
done
for tool in sbatch squeue cmp; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "$tool not found: run this on a login node"
done
[[ -r "$FIREDRAKE_SIF" ]] || fx_die "image $FIREDRAKE_SIF is not readable"
VENV="${FLEXURE_VENV:-$HOME/flexure3d/venv}"
[[ -x "$VENV/bin/python" ]] || fx_die "no Python environment in $VENV"
unset FLEXURE_TO_FIXTURES_DIR
# The same checks that Flexure3D does, before the job and for all designs.
read -r -d '' CHECK <<'EOF' || true
import sys
import numpy as np
from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.settings import MOTIONS

with np.load(sys.argv[1], allow_pickle=False) as data:
    designs, targets, names = data["designs"], data["targets"], data["names"]
shape = Flexure3D().design_space.shape
assert designs.shape[1:] == shape, f"the designs have the shape {designs.shape[1:]}, not {shape}"
assert targets.shape == (len(designs), len(MOTIONS)) and len(set(names.tolist())) == len(designs)
assert np.isfinite(designs).all() and designs.min() >= 0 and designs.max() <= 1
assert (targets > 0).all() and (targets <= 1).all()
print(len(designs))
EOF
COUNT="$(cd / && "$VENV/bin/python" -W ignore -c "$CHECK" "$(realpath "$DESIGNS")")" ||
  fx_die "$DESIGNS is not a file of designs, or $VENV cannot import EngiBench (message above)"
[[ "$COUNT" =~ ^[1-9][0-9]*$ ]] || fx_die "unexpected number of designs: '$COUNT'"

RUN_DIR="$FLEXURE_SCRATCH/evaluate/$NAME"
if [[ -e "$RUN_DIR/designs.npz" ]]; then
  cmp -s "$DESIGNS" "$RUN_DIR/designs.npz" ||
    fx_die "$RUN_DIR has results of another file with the same name. Give this one a new name."
  if ! cmp -s "$SCRIPT_DIR/evaluate_designs.py" "$RUN_DIR/evaluate_designs.py"; then
    fx_warn "evaluate_designs.py has changed since the first submission; the new one is used for the missing designs"
  fi
fi
JOB_NAME="flexure-eval-$NAME"
queue="$(squeue -h -u "$(id -un)" -o '%i %j')" || fx_die "the queue cannot be read; try again"
queued="$(awk -v name="$JOB_NAME" '$2 == name { print $1 }' <<<"$queue" | tr '\n' ' ')"
[[ -z "$queued" ]] || fx_die "this file is in the queue already: job $queued"
have=0
if [[ -d "$RUN_DIR" ]]; then
  have="$(find "$RUN_DIR" -maxdepth 1 -name 'design-*.json' | wc -l)"
fi
((have < COUNT)) || fx_die "all $COUNT designs have a result in $RUN_DIR. Collect them with collect_eval.sh $NAME."
MINUTES=$((15 + ((COUNT - have) * 15 + 59) / 60))
((MINUTES >= 25)) || MINUTES=25
((MINUTES <= 235)) || MINUTES=235
echo "checks passed: $COUNT designs, $have of them have a result; environment file, image, Python environment"
printf 'limit: %d minutes with 16 cores, at most %d CPU-hours\n' "$MINUTES" "$(((MINUTES * 16 + 59) / 60))"

args=(--job-name="$JOB_NAME" --ntasks="$((WORKERS * RANKS))" --mem-per-cpu=3G --time="$MINUTES"
  --output="$RUN_DIR/job.out" --error="$RUN_DIR/job.err")
envs=(FX_RUN_DIR="$RUN_DIR" FX_WORKERS="$WORKERS" FX_RANKS="$RANKS" FX_VENV="$VENV")
printf 'command  env'
printf ' %q' "${envs[@]}" sbatch --export=ALL "${args[@]}" "$SCRIPT_DIR/eval_job.sh"
printf '\n'
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
  exit 0
fi
mkdir -p "$RUN_DIR"
cp "$DESIGNS" "$RUN_DIR/designs.npz"
cp "$SCRIPT_DIR/evaluate_designs.py" "$RUN_DIR/evaluate_designs.py"
out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$SCRIPT_DIR/eval_job.sh" 2>&1)" || fx_die "sbatch failed: $out"
job="${out%%;*}"
[[ "$job" =~ ^[0-9]+$ ]] || fx_die "sbatch gave no job number: $out"
printf '%s\n' "$job" >>"$RUN_DIR/jobs.txt"
echo "submitted: job $job"
echo "results:   $RUN_DIR/results.txt"
