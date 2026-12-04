#!/bin/bash
# Simulate a file of designs with Flexure3D on Euler as one Slurm batch job.
#
# submit_eval.sh submits this file with the job size on the sbatch command line and the
# settings in the environment. Do not submit it by hand. Several containers work at the same
# time, each with its own cores (evaluate_designs.py). EngiBench starts them itself, with the
# copy of flexure_to from its own package.
#
# Environment:
#   FX_RUN_DIR   the job's folder inside $FLEXURE_SCRATCH, with designs.npz and evaluate_designs.py
#   FX_WORKERS   containers at once
#   FX_RANKS     MPI ranks in each
#   FX_VENV      Python environment with EngiBench and scipy
#   FIREDRAKE_SIF, FLEXURE_ENGIBENCH_DIR, FLEXURE_SCRATCH  from the env file
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tmp=20G
#SBATCH --open-mode=append
#SBATCH --no-requeue

if [ -z "${BASH_VERSION:-}" ]; then
  echo "eval_job.sh: needs bash" >&2
  exit 2
fi
set -euo pipefail

say() { printf '[eval] %s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

for var in FX_RUN_DIR FX_WORKERS FX_RANKS FX_VENV FIREDRAKE_SIF FLEXURE_ENGIBENCH_DIR FLEXURE_SCRATCH; do
  [[ -n "${!var:-}" ]] || die "$var is not set. Submit this job with submit_eval.sh."
done
[[ -s "$FX_RUN_DIR/designs.npz" ]] || die "$FX_RUN_DIR/designs.npz does not exist"
[[ -x "$FX_VENV/bin/python" ]] || die "$FX_VENV has no bin/python"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"

# The env file names the clone of TO_fixtures for the dataset jobs. Here the copy in the
# package has to be used.
unset FLEXURE_TO_FIXTURES_DIR

# EngiBench puts its working folders and the compiled kernels into the temporary folder.
# It has to be on the node's own disk, never on the shared file system.
TMPBASE=""
for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" "/scratch/${USER:-$(id -un)}"; do
  case "$cand/" in
    / | "$FLEXURE_SCRATCH"/* | "${SCRATCH:-/nonexistent}"/*) continue ;;
  esac
  if mkdir -p "$cand/flexure-eval-${SLURM_JOB_ID:-$$}" 2>/dev/null; then
    TMPBASE="$cand/flexure-eval-${SLURM_JOB_ID:-$$}"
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

# Several mpiexec in one job would each choose cores without knowing of the others, and could
# all take the same ones. MPI is told not to bind processes; they then stay on the cores that
# evaluate_designs.py gives to their container. Apptainer passes variables with this prefix on
# even when it starts with a clean environment. The first is for Open MPI 4, the second for 5.
export APPTAINERENV_OMPI_MCA_hwloc_base_binding_policy=none
export APPTAINERENV_PRTE_MCA_hwloc_default_binding_policy=none

cd "$FX_RUN_DIR"
ln -sfn "$FIREDRAKE_SIF" firedrake_2026.4.2.sif
say "==== evaluation, job ${SLURM_JOB_ID:-?} on $(hostname), $FX_WORKERS container(s) with $FX_RANKS rank(s)"
{
  printf 'job %s\nhost %s\n' "${SLURM_JOB_ID:-?}" "$(hostname)"
  lscpu 2>/dev/null | grep -E '^(Model name|NUMA node)' || true
  apptainer --version 2>&1 || true
  printf 'engibench_commit %s\n' "$(git -C "$FLEXURE_ENGIBENCH_DIR" describe --always --dirty --exclude '*' 2>/dev/null || echo '?')"
  "$FX_VENV/bin/python" --version
  "$FX_VENV/bin/python" -m pip list 2>/dev/null | grep -i -E '^(numpy|scipy|engibench) ' || true
} >>node.txt 2>&1

rc=0
"$FX_VENV/bin/python" evaluate_designs.py --designs designs.npz --out . \
  --workers "$FX_WORKERS" --ranks "$FX_RANKS" || rc=$?
say "evaluate_designs.py: exit $rc"
exit "$rc"
