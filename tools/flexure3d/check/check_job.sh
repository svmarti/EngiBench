#!/bin/bash
# Check Flexure3D on Euler as one Slurm batch job.
#
# submit_check.sh submits this file with the job size on the sbatch command line and
# the settings in the environment. Do not submit it by hand. The job links the image to
# the file name that engibench.utils.container looks for in the working folder, and runs
# check_problem.py with the Python environment that has EngiBench installed. EngiBench
# starts the container itself, with the copy of flexure_to from its own package.
#
# Environment:
#   FX_MODE      smoke, full or branch
#   FX_RUN_DIR   the job's folder inside $FLEXURE_SCRATCH
#   FX_RANKS     MPI ranks
#   FX_VENV      Python environment with EngiBench, scipy and pytest
#   FX_CHECKOUT  branch only: the clean checkout of the branch, whose tests are run
#   FIREDRAKE_SIF, FLEXURE_ENGIBENCH_DIR, FLEXURE_SCRATCH, FLEXURE_STORE  from the env file
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tmp=20G
#SBATCH --open-mode=append
#SBATCH --no-requeue

if [ -z "${BASH_VERSION:-}" ]; then
  echo "check_job.sh: needs bash" >&2
  exit 2
fi
set -euo pipefail

say() { printf '[check] %s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

for var in FX_MODE FX_RUN_DIR FX_RANKS FX_VENV FIREDRAKE_SIF FLEXURE_ENGIBENCH_DIR FLEXURE_SCRATCH FLEXURE_STORE; do
  [[ -n "${!var:-}" ]] || die "$var is not set. Submit this job with submit_check.sh."
done
[[ -d "$FX_RUN_DIR" ]] || die "$FX_RUN_DIR does not exist"
[[ -x "$FX_VENV/bin/python" ]] || die "$FX_VENV has no bin/python"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"
extra=()
if [[ "$FX_MODE" == branch ]]; then
  [[ -d "${FX_CHECKOUT:-}/tests" ]] || die "FX_CHECKOUT must be a checkout with a folder tests, got '${FX_CHECKOUT:-}'"
  extra=(--checkout "$FX_CHECKOUT")
  # Nothing but the fresh environment may supply EngiBench.
  unset PYTHONPATH
fi

# The env file names the clone of TO_fixtures for the dataset jobs. Here the copy in the
# package has to be enough.
unset FLEXURE_TO_FIXTURES_DIR

# EngiBench puts its working folders and the compiled kernels into the temporary folder.
# It has to be on the node's own disk, never on the shared file system.
TMPBASE=""
for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" "/scratch/${USER:-$(id -un)}"; do
  case "$cand/" in
    / | "$FLEXURE_SCRATCH"/* | "${SCRATCH:-/nonexistent}"/*) continue ;;
  esac
  if mkdir -p "$cand/flexure-check-${SLURM_JOB_ID:-$$}" 2>/dev/null; then
    TMPBASE="$cand/flexure-check-${SLURM_JOB_ID:-$$}"
    break
  fi
done
[[ -n "$TMPBASE" ]] || die "no node-local scratch folder found (SLURM_TMPDIR, TMPDIR, /scratch/\$USER)"
# shellcheck disable=SC2329 # called by the EXIT trap
cleanup() {
  local rc=$?
  [[ -z "$TMPBASE" || "$TMPBASE" == "/" ]] || rm -rf "$TMPBASE" || true
  say "==== ends with exit $rc"
}
trap cleanup EXIT
trap 'say "received SIGTERM (time limit or scancel)"; exit 143' TERM
export TMPDIR="$TMPBASE" CONTAINER_RUNTIME=apptainer PYTHONDONTWRITEBYTECODE=1

cd "$FX_RUN_DIR"
ln -sfn "$FIREDRAKE_SIF" firedrake_2026.4.2.sif
say "==== $FX_MODE check, job ${SLURM_JOB_ID:-?} on $(hostname), $FX_RANKS rank(s)"
{
  printf 'host %s\n' "$(hostname)"
  lscpu 2>/dev/null | grep -E '^Model name' || true
  apptainer --version 2>&1 || true
  printf 'engibench_commit %s\n' "$(git -C "$FLEXURE_ENGIBENCH_DIR" describe --always --dirty --exclude '*' 2>/dev/null || echo '?')"
  [[ "$FX_MODE" != branch ]] || printf 'checkout_commit %s\n' "$(git -C "$FX_CHECKOUT" log -1 --format='%h %s' 2>/dev/null || echo '?')"
  "$FX_VENV/bin/python" --version
  "$FX_VENV/bin/python" -m pip list 2>/dev/null | grep -i -E '^(numpy|scipy|datasets|gymnasium|matplotlib|engibench|pytest) ' || true
} >node.txt 2>&1

rc=0
"$FX_VENV/bin/python" "$FLEXURE_ENGIBENCH_DIR/tools/flexure3d/check/check_problem.py" "$FX_MODE" \
  --store "$FLEXURE_STORE" --out "$FX_RUN_DIR" --ranks "$FX_RANKS" "${extra[@]}" || rc=$?
say "check_problem.py: exit $rc"
exit "$rc"
