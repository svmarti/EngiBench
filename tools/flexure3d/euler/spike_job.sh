#!/bin/bash
# Part B of task T01 as one Slurm batch job: can EngiBench's container runner
# (engibench/utils/container.py, Apptainer runtime) launch flexure_to?
#
# In T01, submit_t01.sh submitted this file with the job size on the sbatch
# command line (commit 3d1b91e; that script has since become submit_batch.sh,
# which does not submit the spike). The job
#   1. links firedrake_2026.4.2.sif to $FIREDRAKE_SIF in its folder, the file
#      name the runner looks for (env.md rule 9);
#   2. records the host side: Apptainer version and settings, the image's run
#      script, the relevant environment (host_probe.txt);
#   3. runs container_spike.py with the host's python3, which calls
#      container.run for each step and variant and logs every attempt
#      (spike_results.json, spike_summary.txt, attempts/).
# It is not resumable, so it is not requeued.
#
# Environment:
#   FX_RUN_DIR   the job's folder inside $FLEXURE_SCRATCH
#   FX_RANKS     ranks for the mpiexec attempts
#   FIREDRAKE_SIF, FLEXURE_TO_FIXTURES_DIR, FLEXURE_ENGIBENCH_DIR, FLEXURE_SCRATCH
#                from the env file
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tmp=20G
#SBATCH --open-mode=append
#SBATCH --no-requeue

if [ -z "${BASH_VERSION:-}" ]; then
  echo "spike_job.sh: needs bash" >&2
  exit 2
fi
set -euo pipefail

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
say() { printf '[spike] %s %s\n' "$(now)" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

for var in FX_RUN_DIR FX_RANKS FIREDRAKE_SIF FLEXURE_TO_FIXTURES_DIR FLEXURE_ENGIBENCH_DIR FLEXURE_SCRATCH; do
  [[ -n "${!var:-}" ]] || die "$var is not set; see the header of this file."
done
[[ "$FX_RANKS" =~ ^[1-9][0-9]*$ ]] || die "FX_RANKS must be a positive integer, got '$FX_RANKS'"
[[ -d "$FX_RUN_DIR" ]] || die "$FX_RUN_DIR does not exist"
[[ -r "$FIREDRAKE_SIF" ]] || die "image $FIREDRAKE_SIF is not readable"
SPIKE_PY="$FLEXURE_ENGIBENCH_DIR/tools/flexure3d/euler/container_spike.py"
[[ -f "$SPIKE_PY" ]] || die "$SPIKE_PY not found"
[[ -f "$FLEXURE_ENGIBENCH_DIR/engibench/utils/container.py" ]] || die "engibench/utils/container.py not found in $FLEXURE_ENGIBENCH_DIR"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"
command -v python3 >/dev/null 2>&1 || die "python3 is not on PATH on this node"

say "==== spike: job ${SLURM_JOB_ID:-?} on $(hostname), $FX_RANKS rank(s) for the mpiexec attempts"

# Node-local folder for the caches of the variants that use one; never on the
# shared file system.
CACHE_ROOT=""
for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" "/scratch/${USER:-$(id -un)}"; do
  case "$cand/" in
    / | "$FLEXURE_SCRATCH"/* | "${SCRATCH:-/nonexistent}"/*) continue ;;
  esac
  if mkdir -p "$cand/fx3d-spike-${SLURM_JOB_ID:-$$}" 2>/dev/null && [[ -w "$cand/fx3d-spike-${SLURM_JOB_ID:-$$}" ]]; then
    CACHE_ROOT="$cand/fx3d-spike-${SLURM_JOB_ID:-$$}"
    break
  fi
done
[[ -n "$CACHE_ROOT" ]] || die "no node-local scratch folder found (SLURM_TMPDIR, TMPDIR, /scratch/\$USER)"
# shellcheck disable=SC2329 # called by the EXIT trap
cleanup() {
  local rc=$?
  if [[ -n "$CACHE_ROOT" && "$CACHE_ROOT" != "/" ]]; then
    rm -rf "$CACHE_ROOT" || true
  fi
  say "==== spike ends with exit $rc"
  return 0
}
trap cleanup EXIT
trap 'say "received SIGTERM"; exit 143' TERM

cd "$FX_RUN_DIR"
ln -sfn "$FIREDRAKE_SIF" firedrake_2026.4.2.sif

{
  printf 'host probe, %s, host %s\n' "$(now)" "$(hostname)"
  printf -- '-- apptainer --version\n'
  apptainer --version 2>&1 || true
  printf -- '-- python3 --version\n'
  python3 --version 2>&1 || true
  printf -- '-- CPU\n'
  printf 'nproc %s\n' "$(nproc 2>/dev/null || echo '?')"
  lscpu 2>/dev/null | grep -E '^Model name' || true
  printf -- '-- environment (selected)\n'
  env | grep -E '^(SLURM_(JOB_ID|JOB_PARTITION|NTASKS|CPUS_ON_NODE|TMPDIR)|TMPDIR|APPTAINER[A-Z_]*|SINGULARITY[A-Z_]*|CONTAINER_RUNTIME)=' | sort || true
  printf -- '-- /etc/apptainer/apptainer.conf (selected keys)\n'
  grep -E '^[[:space:]]*(sessiondir max size|mount home|mount tmp|mount dev|mount devpts|enable overlay|enable underlay|allow setuid|bind path|config passwd|config group|memory fs type)' \
    /etc/apptainer/apptainer.conf 2>&1 || true
  printf -- '-- apptainer inspect --runscript\n'
  apptainer inspect --runscript firedrake_2026.4.2.sif 2>&1 || true
  printf -- '-- node-local cache root\n'
  printf '%s\n' "$CACHE_ROOT"
  df -h "$CACHE_ROOT" 2>&1 | tail -n 1 || true
} >host_probe.txt 2>&1
say "host probe written to host_probe.txt"

export CONTAINER_RUNTIME=apptainer
rc=0
python3 "$SPIKE_PY" --out "$FX_RUN_DIR" --engibench "$FLEXURE_ENGIBENCH_DIR" \
  --to-fixtures "$FLEXURE_TO_FIXTURES_DIR" --cache-root "$CACHE_ROOT" --ranks "$FX_RANKS" || rc=$?
say "container_spike.py exit $rc"
exit "$rc"
