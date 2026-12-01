#!/bin/bash
# One flexure_to run and its evaluations as one Slurm batch job (task T01).
#
# submit_t01.sh submits this file: it sets the job size (tasks, memory, time,
# log files) on the sbatch command line and passes the settings below in the
# environment. Do not submit it by hand. In order, the job
#   1. records the node, its CPU type and the container's versions;
#   2. runs the optimisation, resumes it, or skips it if it has finished;
#   3. evaluates the result at each cutoff in FX_CUTOFFS
#      (`evaluate --geometry export`), skipping cutoffs that have a report.
# Every solve goes through the container's mpiexec with flexure_to's per-rank
# cache wrapper and node-local JIT caches, as in flexure_to's own batch script
# (the launch proven on Euler by job 21103170), also with one rank.
#
# Safe to requeue (Euler's PreemptMode is REQUEUE). A second start
#   - appends to the same Slurm log files, under a banner with its attempt
#     number (SLURM_RESTART_COUNT);
#   - resumes the run from its newest readable cycle_NNN.npz (flexure_to
#     --resume continues history.csv); an unreadable newest snapshot is moved
#     to partial/;
#   - starts afresh if there is no snapshot, after moving the earlier
#     attempt's files from run/ to run.before-attempt<k>/;
#   - skips steps whose output exists.
# One line per step (attempt, start, end, seconds, exit code) goes to
# steps.tsv; node-<k>.txt and container-<k>.txt describe attempt k.
#
# Environment (set by submit_t01.sh):
#   FX_ID          run id (A1 ... A7, smoke)
#   FX_RUN_DIR     the job's folder inside $FLEXURE_SCRATCH; holds input.yaml
#   FX_RANKS       MPI ranks for every solve
#   FX_CUTOFFS     evaluation cutoffs, space separated. 0.5 writes
#                  run/evaluation.json, any other c run/evaluation_cutoff<c>.json
#   FIREDRAKE_SIF, FLEXURE_TO_FIXTURES_DIR, FLEXURE_SCRATCH  from the env file
#
# Exit status: 0 if the run finished and every evaluation wrote its report;
# otherwise the run's exit code, or 1 if only an evaluation is missing.
#
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tmp=20G
#SBATCH --open-mode=append
#SBATCH --requeue

if [ -z "${BASH_VERSION:-}" ]; then
  echo "flexure_job.sh: needs bash" >&2
  exit 2
fi
set -euo pipefail

ATTEMPT="${SLURM_RESTART_COUNT:-0}"
JOB="${SLURM_JOB_ID:-nojob}"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
utc() { date -u -d "@$1" '+%Y-%m-%dT%H:%M:%SZ'; }
say() { printf '[job] %s %s\n' "$(now)" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

# ---------------------------------------------------------------- settings
for var in FX_ID FX_RUN_DIR FX_RANKS FX_CUTOFFS FIREDRAKE_SIF FLEXURE_TO_FIXTURES_DIR FLEXURE_SCRATCH; do
  [[ -n "${!var:-}" ]] || die "$var is not set. Submit this job with submit_t01.sh."
done
[[ "$FX_RANKS" =~ ^[1-9][0-9]*$ ]] || die "FX_RANKS must be a positive integer, got '$FX_RANKS'"
read -r -a CUTOFFS <<<"$FX_CUTOFFS"
[[ ${#CUTOFFS[@]} -ge 1 ]] || die "FX_CUTOFFS is empty"
for c in "${CUTOFFS[@]}"; do
  [[ "$c" =~ ^0\.[0-9]+$ ]] || die "cutoff '$c' is not of the form 0.x"
done

RUN="$FX_RUN_DIR"
OUT="$RUN/run"
RUNHOME="$RUN/container_home"
STEPS="$RUN/steps.tsv"
WT="$FLEXURE_TO_FIXTURES_DIR"
SIF="$FIREDRAKE_SIF"

case "$RUN/" in
  "$FLEXURE_SCRATCH"/*) ;;
  *) die "FX_RUN_DIR ($RUN) must lie inside FLEXURE_SCRATCH ($FLEXURE_SCRATCH), the folder bound into the container" ;;
esac
[[ -f "$RUN/input.yaml" ]] || die "$RUN/input.yaml is missing"
[[ -r "$SIF" ]] || die "image $SIF is not readable"
[[ -f "$WT/flexure_to/cli.py" && -f "$WT/flexure_to/mpi_rank_cache.sh" ]] ||
  die "$WT is not a TO_fixtures clone (flexure_to/cli.py or mpi_rank_cache.sh missing)"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"

say "==== $FX_ID: attempt $ATTEMPT of job $JOB on $(hostname), $FX_RANKS rank(s), cutoffs ${CUTOFFS[*]}"

# ---------------------------------------------------------------- node-local scratch
# As in flexure_to's batch script: the JIT caches (about 156k files for one
# n = 40 run) go to node-local disk, never to the shared file system, and one
# folder per job and attempt, because mpi_rank_cache.sh keys them by rank only.
TMPBASE=""
for cand in "${SLURM_TMPDIR:-}" "${TMPDIR:-}" "/scratch/${USER:-$(id -un)}"; do
  case "$cand/" in
    / | "$FLEXURE_SCRATCH"/* | "${SCRATCH:-/nonexistent}"/*) continue ;;
  esac
  if mkdir -p "$cand/fx3d-$JOB-$ATTEMPT" 2>/dev/null && [[ -w "$cand/fx3d-$JOB-$ATTEMPT" ]]; then
    TMPBASE="$cand/fx3d-$JOB-$ATTEMPT"
    break
  fi
done
CREATED_TMP=""
if [[ -n "$TMPBASE" ]]; then
  CREATED_TMP="$TMPBASE"
  export TMPDIR="$TMPBASE"
else
  export TMPDIR="$RUN/tmp"
  mkdir -p "$TMPDIR"
  say "WARNING: no node-local scratch found; JIT caches go to the shared file system ($TMPDIR)" >&2
fi
export XDG_CACHE_HOME="$TMPDIR/xdg"
export PYOP2_CACHE_DIR="$TMPDIR/pyop2"
export FIREDRAKE_TSFC_KERNEL_CACHE_DIR="$TMPDIR/tsfc"
mkdir -p "$XDG_CACHE_HOME" "$PYOP2_CACHE_DIR" "$FIREDRAKE_TSFC_KERNEL_CACHE_DIR" "$RUNHOME" "$OUT"
say "TMPDIR=$TMPDIR SLURM_TMPDIR=${SLURM_TMPDIR:-} partition=${SLURM_JOB_PARTITION:-?}"

# ---------------------------------------------------------------- step log and traps
step_log() { # STEP T0 T1 EXIT NOTE
  if [[ ! -f "$STEPS" ]]; then
    printf 'job_id\tattempt\tstep\tstart_utc\tend_utc\tseconds\texit\tnote\n' >"$STEPS"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$JOB" "$ATTEMPT" "$1" "$(utc "$2")" "$(utc "$3")" \
    "$(($3 - $2))" "$4" "${5:-}" >>"$STEPS"
}

CURRENT_STEP=""
STEP_T0=0
# shellcheck disable=SC2329 # called by the EXIT trap
cleanup() {
  local rc=$?
  # Defensive: an empty or root path must never widen the delete.
  if [[ -n "$RUN" && "$RUN" != "/" ]]; then
    rm -rf "$RUNHOME" "$RUN/tmp" || true
  fi
  if [[ -n "$CREATED_TMP" && "$CREATED_TMP" != "/" ]]; then
    rm -rf "$CREATED_TMP" || true
  fi
  say "==== $FX_ID: attempt $ATTEMPT ends with exit $rc"
  return 0
}
# shellcheck disable=SC2329 # called by the TERM trap
on_term() {
  say "received SIGTERM (time limit, preemption or scancel) during '${CURRENT_STEP:-setup}'"
  if [[ -n "$CURRENT_STEP" ]]; then
    step_log "$CURRENT_STEP" "$STEP_T0" "$(date +%s)" 143 "terminated by SIGTERM" || true
  fi
  exit 143
}
trap cleanup EXIT
trap on_term TERM
trap 'exit 130' INT

# ---------------------------------------------------------------- container launches
# The launch of job 21103170: flexure_to is imported from the clone, which is
# the working directory; the scratch folder and the node-local TMPDIR are bound.
in_container() {
  (cd "$WT" && apptainer exec --home "$RUNHOME" --bind "$FLEXURE_SCRATCH:$FLEXURE_SCRATCH" \
    --bind "$TMPDIR:$TMPDIR" "$SIF" "$@")
}
cli_mpi() { # RANKS ARGS... : python3 -m flexure_to.cli ARGS under mpiexec -n RANKS
  local ranks="$1"
  shift
  in_container mpiexec -n "$ranks" bash "$WT/flexure_to/mpi_rank_cache.sh" python3 -m flexure_to.cli "$@"
}
npz_readable() { # FILE: 0 if the snapshot opens and holds the resume keys
  in_container python3 -c '
import sys
import numpy
with numpy.load(sys.argv[1]) as data:
    for key in ("x_grid", "next_cycle"):
        data[key]
' "$1" >/dev/null 2>&1
}

# ---------------------------------------------------------------- 1. node and container
{
  printf 'attempt %s of job %s, %s\n' "$ATTEMPT" "$JOB" "$(now)"
  printf 'host %s\n' "$(hostname)"
  env | grep -E '^SLURM_(JOB_ID|JOB_NAME|JOB_PARTITION|JOB_NODELIST|NTASKS|CPUS_ON_NODE|MEM_PER_CPU|RESTART_COUNT|SUBMIT_DIR|JOB_QOS)=' | sort || true
  printf 'TMPDIR %s\n' "$TMPDIR"
  printf 'nproc %s\n' "$(nproc 2>/dev/null || echo '?')"
  lscpu 2>/dev/null | grep -E '^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|NUMA node\(s\)|L3 cache|CPU max MHz)' || true
  if command -v scontrol >/dev/null 2>&1; then
    scontrol show node "$(hostname -s)" 2>/dev/null | grep -oE '(ActiveFeatures|AvailableFeatures|CPUTot|RealMemory|Partitions)=[^ ]*' || true
  fi
  free -g 2>/dev/null | head -n 2 || true
  df -h "$TMPDIR" 2>/dev/null | tail -n 1 || true
} >"$RUN/node-$ATTEMPT.txt" 2>&1
grep -E '^(host|Model name)' "$RUN/node-$ATTEMPT.txt" | sed 's/^/[job] /' || true

T0=$(date +%s)
rc=0
{
  printf 'TO_fixtures: %s\n' "$(git --no-optional-locks -C "$WT" describe --tags --always --dirty 2>/dev/null || echo '?')"
  in_container bash -c '
    printf "python: "; python3 --version
    python3 -c "import importlib.metadata as m; print(\"firedrake:\", m.version(\"firedrake\"))" 2>&1 | tail -n 1 || true
    python3 -m flexure_to.cli --version || true
    echo "mpiexec --version:"; mpiexec --version 2>&1 | head -n 3 || true
    printenv | grep -E "^(OMP_NUM_THREADS|OPENBLAS_NUM_THREADS|MKL_NUM_THREADS|PETSC_DIR|PETSC_ARCH)=" | sort || true'
} >"$RUN/container-$ATTEMPT.txt" 2>&1 || rc=$?
step_log container-info "$T0" "$(date +%s)" "$rc"
sed 's/^/[job] /' "$RUN/container-$ATTEMPT.txt" || true

# ---------------------------------------------------------------- 2. the run
STATE=fresh
SNAPSHOT=""
if [[ -s "$OUT/summary.json" && -s "$OUT/to_final.npz" ]]; then
  STATE="done"
else
  mapfile -t SNAPS < <(find "$OUT" -maxdepth 1 -name 'cycle_*.npz' -printf '%f\n' | sort -r)
  for snap in "${SNAPS[@]}"; do
    if npz_readable "$OUT/$snap"; then
      STATE=resume
      SNAPSHOT="$OUT/$snap"
      break
    fi
    mkdir -p "$RUN/partial"
    mv "$OUT/$snap" "$RUN/partial/$snap.before-attempt$ATTEMPT"
    say "snapshot $snap is unreadable (a kill mid-write); moved to partial/"
  done
  if [[ "$STATE" == fresh && -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    mv "$OUT" "$RUN/run.before-attempt$ATTEMPT"
    mkdir -p "$OUT"
    say "no readable snapshot; the earlier attempt's files are in run.before-attempt$ATTEMPT/"
  fi
fi

RUN_RC=0
CURRENT_STEP=run
STEP_T0=$(date +%s)
case "$STATE" in
  done)
    say "run: summary.json and to_final.npz exist, skipping the optimisation"
    step_log run "$STEP_T0" "$STEP_T0" 0 "skipped: finished in an earlier attempt"
    ;;
  resume)
    say "run: resuming from $(basename "$SNAPSHOT")"
    cli_mpi "$FX_RANKS" run "$RUN/input.yaml" --out "$OUT" --resume "$SNAPSHOT" || RUN_RC=$?
    step_log run "$STEP_T0" "$(date +%s)" "$RUN_RC" "resumed from $(basename "$SNAPSHOT")"
    ;;
  fresh)
    say "run: starting"
    cli_mpi "$FX_RANKS" run "$RUN/input.yaml" --out "$OUT" || RUN_RC=$?
    step_log run "$STEP_T0" "$(date +%s)" "$RUN_RC" "fresh start"
    ;;
esac
CURRENT_STEP=""
say "run: exit $RUN_RC"

# ---------------------------------------------------------------- 3. evaluations
EVAL_MISSING=0
for c in "${CUTOFFS[@]}"; do
  if [[ "$c" == "0.5" ]]; then
    report="$OUT/evaluation.json"
  else
    report="$OUT/evaluation_cutoff$c.json"
  fi
  STEP_T0=$(date +%s)
  if [[ -s "$report" ]]; then
    # flexure_to writes the report through a temporary file and a rename, so
    # an existing report is complete.
    step_log "evaluate-$c" "$STEP_T0" "$STEP_T0" 0 "skipped: $(basename "$report") exists"
    continue
  fi
  if [[ ! -s "$OUT/summary.json" ]]; then
    say "evaluate $c: no summary.json, the run did not finish; skipped"
    step_log "evaluate-$c" "$STEP_T0" "$STEP_T0" -1 "skipped: no summary.json"
    EVAL_MISSING=1
    continue
  fi
  CURRENT_STEP="evaluate-$c"
  say "evaluate: cutoff $c -> $(basename "$report")"
  rc=0
  cli_mpi "$FX_RANKS" evaluate --run "$OUT" --geometry export --cutoff "$c" --out "$report" || rc=$?
  if [[ -s "$report" ]]; then
    step_log "evaluate-$c" "$STEP_T0" "$(date +%s)" "$rc" "wrote $(basename "$report")"
  else
    step_log "evaluate-$c" "$STEP_T0" "$(date +%s)" "$rc" "no report"
    EVAL_MISSING=1
  fi
  CURRENT_STEP=""
  say "evaluate $c: exit $rc"
done

if [[ "$RUN_RC" -ne 0 ]]; then
  exit "$RUN_RC"
fi
exit "$EVAL_MISSING"
