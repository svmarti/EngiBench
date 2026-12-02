#!/bin/bash
# Check Flexure3D.simulate_verbose on Euler as one Slurm batch job.
#
# submit_simulate.sh submits this file with the job size on the sbatch command line and
# the settings in the environment. Do not submit it by hand. The job links the image to
# the file name that engibench.utils.container looks for in the working folder, and runs
# check_simulate.py with the Python environment that has EngiBench installed. EngiBench
# starts the container itself; this is what the check is about.
#
# Environment:
#   FX_MODE      smoke or full
#   FX_RUN_DIR   the job's folder inside $FLEXURE_SCRATCH
#   FX_RANKS     MPI ranks
#   FX_VENV      Python environment with EngiBench and scipy
#   FIREDRAKE_SIF, FLEXURE_TO_FIXTURES_DIR, FLEXURE_ENGIBENCH_DIR, FLEXURE_SCRATCH,
#   FLEXURE_STORE  from the env file
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tmp=20G
#SBATCH --open-mode=append
#SBATCH --no-requeue

if [ -z "${BASH_VERSION:-}" ]; then
  echo "simulate_job.sh: needs bash" >&2
  exit 2
fi
set -euo pipefail

say() { printf '[simulate] %s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

for var in FX_MODE FX_RUN_DIR FX_RANKS FX_VENV FIREDRAKE_SIF FLEXURE_TO_FIXTURES_DIR FLEXURE_ENGIBENCH_DIR FLEXURE_SCRATCH FLEXURE_STORE; do
  [[ -n "${!var:-}" ]] || die "$var is not set. Submit this job with submit_simulate.sh."
done
[[ -d "$FX_RUN_DIR" ]] || die "$FX_RUN_DIR does not exist"
[[ -x "$FX_VENV/bin/python" ]] || die "$FX_VENV has no bin/python"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"

# EngiBench puts its working folders and the compiled kernels into the temporary folder.
# It has to be on the node's own disk, never on the shared file system.
TMPBASE=""
for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" "/scratch/${USER:-$(id -un)}"; do
  case "$cand/" in
    / | "$FLEXURE_SCRATCH"/* | "${SCRATCH:-/nonexistent}"/*) continue ;;
  esac
  if mkdir -p "$cand/fx3d-simulate-${SLURM_JOB_ID:-$$}" 2>/dev/null; then
    TMPBASE="$cand/fx3d-simulate-${SLURM_JOB_ID:-$$}"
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
export TMPDIR="$TMPBASE" CONTAINER_RUNTIME=apptainer FLEXURE_TO_FIXTURES_DIR PYTHONDONTWRITEBYTECODE=1

cd "$FX_RUN_DIR"
ln -sfn "$FIREDRAKE_SIF" firedrake_2026.4.2.sif
say "==== $FX_MODE check, job ${SLURM_JOB_ID:-?} on $(hostname), $FX_RANKS rank(s)"
{
  printf 'host %s\n' "$(hostname)"
  lscpu 2>/dev/null | grep -E '^Model name' || true
  apptainer --version 2>&1 || true
  printf 'engibench_commit %s\n' "$(git -C "$FLEXURE_ENGIBENCH_DIR" describe --always --dirty --exclude '*' 2>/dev/null || echo '?')"
  printf 'to_fixtures %s\n' "$(git --no-optional-locks -C "$FLEXURE_TO_FIXTURES_DIR" describe --tags --always --dirty 2>/dev/null || echo '?')"
  "$FX_VENV/bin/python" --version
  "$FX_VENV/bin/python" -m pip list 2>/dev/null | grep -i -E '^(numpy|scipy|datasets|gymnasium|matplotlib|engibench) ' || true
} >node.txt 2>&1

rc=0
"$FX_VENV/bin/python" "$FLEXURE_ENGIBENCH_DIR/tools/flexure3d/euler/check_simulate.py" "$FX_MODE" \
  --store "$FLEXURE_STORE/t03" --out "$FX_RUN_DIR" --ranks "$FX_RANKS" || rc=$?
say "check_simulate.py: exit $rc"
exit "$rc"
