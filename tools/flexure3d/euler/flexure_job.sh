#!/bin/bash
# One dataset sample as one task of a Slurm job array.
#
# submit_batch.sh submits this file: it sets the job size (tasks, memory, time,
# array, log files) on the sbatch command line and passes the settings below in
# the environment. Do not submit it by hand. The array index selects a line of
# the task file, which names the sample. For that sample the job
#   1. records the node, its CPU type and the container's versions;
#   2. runs the optimisation (`flexure_to run`), or resumes it;
#   3. evaluates the last design as a continuous field and as the exporter's
#      discrete one (`flexure_to evaluate --geometry export`);
#   4. assembles the row (dataset/assemble_row.py);
#   5. copies what must be kept to $FLEXURE_STORE: the row, the text files, the
#      evaluation, to_final.npz and the one evaluated snapshot. The full run
#      folder stays on $SCRATCH.
# With FX_MODE=reeval it solves the stored discrete design of a finished sample
# once more and compares the alphas (dataset/reevaluate.py).
#
# Every solve goes through the container's mpiexec with flexure_to's per-rank
# cache wrapper and node-local JIT caches, as in flexure_to's own batch script.
#
# A run is judged by summary.json, not by its exit code: flexure_to exits with
# status 0 even when its first cycle fails. A run without a recorded cycle gives
# no row. Both solves have a time limit of their own that ends before the job's,
# because a failing MPI run can hang instead of exiting.
#
# Safe to submit again and to requeue (Euler's PreemptMode is REQUEUE). A
# second start does nothing if the row is in the store, skips every step whose
# output exists, and resumes the run from its newest readable cycle_NNN.npz (an
# unreadable one, from a kill while it was written, is moved to partial/). If
# there is none, it moves the earlier files to run.before-<job>/ and starts
# afresh.
#
# Files in the sample folder, besides flexure_to's run/:
#   outcome.txt               how the latest start ended: one word, a tab, a text
#   job-<job>-<k>.out, .err   log of job <job>, start <k>
#   steps.tsv                 one line per step: start, end, seconds, exit code
#   node-*.txt, container-*.txt, sacct.txt, submit.txt
#
# Words in outcome.txt: "row" (done), "started" (running, or killed), "run-timeout",
# "run-incomplete", "zero-cycles", "no-evaluation", "no-row", "not-stored"; for a
# re-evaluation "reevaluated" or "no-reevaluation".
#
# Environment (set by submit_batch.sh):
#   FX_MODE          sample or reeval
#   FX_SUBMISSION    folder of this submission: code/ (a copy of the dataset
#                    package, so a requeued job runs the code it was submitted
#                    with) and submit.txt
#   FX_TASKS         task file: index, sample id, cutoff; separated by tabs
#   FX_BATCH_DIR     the batch's folder inside $FLEXURE_SCRATCH
#   FX_STORE_DIR     the batch's folder inside $FLEXURE_STORE
#   FX_RANKS         MPI ranks for every solve
#   FX_TIME_LIMIT_S  the job's time limit in seconds
#   FIREDRAKE_SIF, FLEXURE_TO_FIXTURES_DIR, FLEXURE_SCRATCH  from the env file
#
# Exit status: 0 if the row (or the comparison) exists at the end, 1 if not,
# 2 for a wrong setup.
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

JOB_T0="$(date +%s)"
ATTEMPT="${SLURM_RESTART_COUNT:-0}"

now() { date -u '+%Y-%m-%dT%H:%M:%SZ'; }
utc() { date -u -d "@$1" '+%Y-%m-%dT%H:%M:%SZ'; }
say() { printf '[job] %s %s\n' "$(now)" "$*"; }
die() {
  say "ERROR: $*" >&2
  exit 2
}

# ---------------------------------------------------------------- settings
for var in FX_MODE FX_SUBMISSION FX_TASKS FX_BATCH_DIR FX_STORE_DIR FX_RANKS FX_TIME_LIMIT_S \
  FIREDRAKE_SIF FLEXURE_TO_FIXTURES_DIR FLEXURE_SCRATCH SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_ID; do
  [[ -n "${!var:-}" ]] || die "$var is not set. Submit this job with submit_batch.sh."
done
[[ "$FX_MODE" == sample || "$FX_MODE" == reeval ]] || die "FX_MODE must be sample or reeval, got '$FX_MODE'"
[[ "$FX_RANKS" =~ ^[1-9][0-9]*$ ]] || die "FX_RANKS must be a positive integer, got '$FX_RANKS'"
[[ "$FX_TIME_LIMIT_S" =~ ^[1-9][0-9]*$ ]] || die "FX_TIME_LIMIT_S must be a number of seconds, got '$FX_TIME_LIMIT_S'"
[[ -f "$FX_TASKS" ]] || die "task file $FX_TASKS is missing"

ID=""
CUTOFF=""
while IFS=$'\t' read -r index sample cut; do
  if [[ "$index" == "$SLURM_ARRAY_TASK_ID" ]]; then
    ID="$sample"
    CUTOFF="$cut"
  fi
done <"$FX_TASKS"
[[ -n "$ID" ]] || die "$FX_TASKS has no line for array index $SLURM_ARRAY_TASK_ID"
[[ "$CUTOFF" =~ ^0\.[0-9]+$ ]] || die "cutoff '$CUTOFF' of $ID is not of the form 0.x"

# The array form of the job id: as a plain number, the id of one of the tasks
# equals the id of the whole array.
JOB="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
RUN="$FX_BATCH_DIR/$ID"
OUT="$RUN/run"
STORED="$FX_STORE_DIR/$ID"
WT="$FLEXURE_TO_FIXTURES_DIR"
SIF="$FIREDRAKE_SIF"
# A re-evaluation keeps its files apart, so the row's own records stay as they are.
REC="$RUN"
[[ "$FX_MODE" == sample ]] || REC="$RUN/reeval"
RUNHOME="$REC/container_home"
STEPS="$REC/steps.tsv"
OUTCOME="$REC/outcome.txt"

for dir in "$RUN" "$FX_SUBMISSION"; do
  case "$dir/" in
    "$FLEXURE_SCRATCH"/*) ;;
    *) die "$dir must lie inside FLEXURE_SCRATCH ($FLEXURE_SCRATCH), the folder bound into the container" ;;
  esac
done
[[ -f "$RUN/input.yaml" && -f "$RUN/spec.json" ]] || die "$RUN has no input.yaml or spec.json"
[[ -f "$FX_SUBMISSION/code/dataset/assemble_row.py" && -f "$FX_SUBMISSION/submit.txt" ]] ||
  die "$FX_SUBMISSION has no code/dataset/ or submit.txt"
[[ -r "$SIF" ]] || die "image $SIF is not readable"
[[ -f "$WT/flexure_to/cli.py" && -f "$WT/flexure_to/mpi_rank_cache.sh" ]] ||
  die "$WT is not a TO_fixtures clone (flexure_to/cli.py or mpi_rank_cache.sh missing)"
command -v apptainer >/dev/null 2>&1 || die "apptainer is not on PATH"

mkdir -p "$REC"
LOG="$REC/job-$JOB-$ATTEMPT"
say "sample $ID ($FX_MODE), job $JOB, start $ATTEMPT on $(hostname). The log continues in $LOG.out and .err"
exec >>"$LOG.out" 2>>"$LOG.err"
say "==== $ID ($FX_MODE): start $ATTEMPT of job $JOB on $(hostname), $FX_RANKS rank(s), cutoff $CUTOFF, limit $FX_TIME_LIMIT_S s"

# finish EXIT WORD TEXT...: record how this start ended and exit.
finish() {
  local rc="$1" word="$2"
  shift 2
  printf '%s\t%s\n' "$word" "$* (job $JOB, start $ATTEMPT, $(now))" >"$OUTCOME"
  say "outcome: $word: $*"
  exit "$rc"
}

# ---------------------------------------------------------------- nothing to do?
if [[ "$FX_MODE" == sample && -s "$STORED/row.json" ]]; then
  finish 0 row "the row is already in the store"
fi
if [[ "$FX_MODE" == reeval ]]; then
  [[ ! -s "$STORED/reeval.json" ]] || finish 0 reevaluated "the comparison is already in the store"
  [[ -s "$RUN/row.json" && -s "$OUT/summary.json" ]] || finish 1 no-reevaluation "$ID has no row in $RUN"
fi
printf 'started\tjob %s, start %s, %s\n' "$JOB" "$ATTEMPT" "$(now)" >"$OUTCOME"

# ---------------------------------------------------------------- node-local scratch
# As in flexure_to's batch script: the JIT caches (about 156k files for one
# n = 40 run) go to node-local disk, never to the shared file system, and one
# folder per job and start, because mpi_rank_cache.sh keys them by rank only.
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
  export TMPDIR="$REC/tmp"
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
  if [[ -n "$REC" && "$REC" != "/" ]]; then
    rm -rf "$RUNHOME" "$REC/tmp" || true
  fi
  if [[ -n "$CREATED_TMP" && "$CREATED_TMP" != "/" ]]; then
    rm -rf "$CREATED_TMP" || true
  fi
  say "==== $ID ($FX_MODE): start $ATTEMPT ends with exit $rc"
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
# The launch of the 16 Nov reference run: flexure_to is imported from the clone,
# which is the working directory; the scratch folder and the node-local TMPDIR
# are bound. STEP_LIMIT, if set, is the step's own time limit in seconds.
STEP_LIMIT=""
in_container() {
  local -a limit=()
  [[ -z "$STEP_LIMIT" ]] || limit=(timeout --kill-after=60 "$STEP_LIMIT")
  (cd "$WT" && "${limit[@]}" apptainer exec --home "$RUNHOME" --bind "$FLEXURE_SCRATCH:$FLEXURE_SCRATCH" \
    --bind "$TMPDIR:$TMPDIR" "$SIF" "$@")
}
cli_mpi() { # ARGS... : python3 -m flexure_to.cli ARGS under mpiexec
  in_container mpiexec -n "$FX_RANKS" bash "$WT/flexure_to/mpi_rank_cache.sh" python3 -m flexure_to.cli "$@"
}
# One of our own modules. They import neither Firedrake nor MPI, so unlike a solve
# they can run without mpiexec (inside a job, MPI fails to start that way).
dataset_py() { # MODULE ARGS...
  in_container env PYTHONPATH="$FX_SUBMISSION/code" python3 -m "dataset.$1" "${@:2}"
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
timed_out() { [[ "$1" -eq 124 || "$1" -eq 137 ]]; } # exit codes of `timeout` (TERM, KILL)
# time_left RESERVE: seconds until RESERVE seconds before the job's time limit.
time_left() { echo $((JOB_T0 + FX_TIME_LIMIT_S - $(date +%s) - $1)); }

# solve STEP RESERVE NOTE ARGS...: one flexure_to call with a time limit that
# leaves RESERVE seconds of the job. Sets RC.
RC=0
solve() {
  local step="$1" note="$3"
  STEP_LIMIT="$(time_left "$2")"
  shift 3
  STEP_T0=$(date +%s)
  if [[ "$STEP_LIMIT" -lt 60 ]]; then
    RC=124
    note="not started: only $STEP_LIMIT s left"
  else
    say "$step: $note, limit $STEP_LIMIT s"
    CURRENT_STEP="$step"
    RC=0
    cli_mpi "$@" || RC=$?
    CURRENT_STEP=""
    if timed_out "$RC"; then
      note+="; stopped after its limit of $STEP_LIMIT s"
    fi
  fi
  STEP_LIMIT=""
  step_log "$step" "$STEP_T0" "$(date +%s)" "$RC" "$note"
  say "$step: exit $RC"
}

# ---------------------------------------------------------------- 1. node and container
cp "$FX_SUBMISSION/submit.txt" "$REC/submit.txt"
{
  printf 'start %s of job %s, %s\n' "$ATTEMPT" "$JOB" "$(now)"
  printf 'host %s\n' "$(hostname)"
  env | grep -E '^SLURM_(JOB_ID|ARRAY_JOB_ID|ARRAY_TASK_ID|JOB_NAME|JOB_PARTITION|JOB_NODELIST|NTASKS|CPUS_ON_NODE|MEM_PER_CPU|RESTART_COUNT|SUBMIT_DIR|JOB_QOS)=' | sort || true
  printf 'TMPDIR %s\n' "$TMPDIR"
  printf 'nproc %s\n' "$(nproc 2>/dev/null || echo '?')"
  lscpu 2>/dev/null | grep -E '^(Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|NUMA node\(s\)|L3 cache|CPU max MHz)' || true
  if command -v scontrol >/dev/null 2>&1; then
    scontrol show node "$(hostname -s)" 2>/dev/null | grep -oE '(ActiveFeatures|AvailableFeatures|CPUTot|RealMemory|Partitions)=[^ ]*' || true
  fi
  free -g 2>/dev/null | head -n 2 || true
  df -h "$TMPDIR" 2>/dev/null | tail -n 1 || true
} >"$REC/node-$JOB-$ATTEMPT.txt" 2>&1
grep -E '^(host|Model name)' "$REC/node-$JOB-$ATTEMPT.txt" | sed 's/^/[job] /' || true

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
} >"$REC/container-$JOB-$ATTEMPT.txt" 2>&1 || rc=$?
step_log container-info "$T0" "$(date +%s)" "$rc"
sed 's/^/[job] /' "$REC/container-$JOB-$ATTEMPT.txt" || true

# ---------------------------------------------------------------- re-evaluation
if [[ "$FX_MODE" == reeval ]]; then
  dataset_py reevaluate prepare "$RUN" || finish 1 no-reevaluation "the input could not be written, see $LOG.err"
  report="$REC/evaluation.json"
  if [[ -s "$report" ]]; then
    say "reeval: $report exists, skipping the solve"
  else
    # flexure_to solves 0/1 fields with linear_rtol 1e-6 and 1000 iterations,
    # because its 1e-8 for continuous fields is out of reach there. Here the
    # "continuum" entry is a 0/1 field too, so it gets the same settings.
    solve reevaluate-"$CUTOFF" 300 "the stored discrete design" evaluate --run "$REC" --from "$REC/design_discrete.npz" \
      --geometry export --cutoff "$CUTOFF" --out "$report" --set solver.linear_rtol=1.0e-06 --set solver.linear_max_it=1000
  fi
  [[ -s "$report" ]] || finish 1 no-reevaluation "flexure_to wrote no report (exit $RC), see $LOG.out"
  dataset_py reevaluate compare "$RUN" || finish 1 no-reevaluation "the comparison failed, see $LOG.err"
  if [[ -d "$STORED" ]]; then
    cp "$report" "$STORED/reeval_evaluation.json"
    cp "$RUN/reeval.json" "$STORED/reeval.json"
  fi
  finish 0 reevaluated "alphas compared in reeval.json"
fi

# ---------------------------------------------------------------- 2. the run
run_state() { dataset_py assemble_row run-state "$OUT"; } # prints: STATE CYCLES STOP-REASON
read -r STATE CYCLES STOPPED < <(run_state) || true
[[ -n "${STATE:-}" ]] || finish 1 run-incomplete "the dataset package does not start in the container, see $LOG.err"

if [[ "$STATE" != finished ]]; then
  SNAPSHOT=""
  if [[ "$STATE" == unfinished ]]; then
    mapfile -t SNAPS < <(find "$OUT" -maxdepth 1 -name 'cycle_*.npz' -printf '%f\n' | sort -r)
    for snap in "${SNAPS[@]}"; do
      if npz_readable "$OUT/$snap"; then
        SNAPSHOT="$OUT/$snap"
        break
      fi
      mkdir -p "$RUN/partial"
      mv "$OUT/$snap" "$RUN/partial/$snap.before-$JOB-$ATTEMPT"
      say "snapshot $snap is unreadable (a kill while it was written); moved to partial/"
    done
  fi
  if [[ -n "$SNAPSHOT" ]]; then
    # What the run step leaves for the evaluation, the row and the copy.
    solve run "$((FX_TIME_LIMIT_S / 3 < 1800 ? FX_TIME_LIMIT_S / 3 : 1800))" "resumed from $(basename "$SNAPSHOT")" \
      run "$RUN/input.yaml" --out "$OUT" --resume "$SNAPSHOT"
  else
    if [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      mv "$OUT" "$RUN/run.before-$JOB-$ATTEMPT"
      mkdir -p "$OUT"
      say "no cycle to resume from; the earlier files are in run.before-$JOB-$ATTEMPT/"
    fi
    solve run "$((FX_TIME_LIMIT_S / 3 < 1800 ? FX_TIME_LIMIT_S / 3 : 1800))" "fresh start" run "$RUN/input.yaml" --out "$OUT"
  fi
  read -r STATE CYCLES STOPPED < <(run_state) || true
  snaps="$(find "$OUT" -maxdepth 1 -name 'cycle_*.npz' | wc -l)"
  case "$STATE" in
    finished) ;;
    zero-cycles) finish 1 zero-cycles "the run ended without a recorded cycle (stopped by: $STOPPED, exit $RC)" ;;
    *)
      if timed_out "$RC"; then
        finish 1 run-timeout "the run was stopped at its time limit with $snaps snapshot(s); submit the batch again to resume it"
      fi
      finish 1 run-incomplete "flexure_to exited with $RC with $snaps snapshot(s) and wrote no summary; submit the batch again to resume it"
      ;;
  esac
fi
say "run: finished with $CYCLES cycle(s), stopped by $STOPPED"

# ---------------------------------------------------------------- 3. the evaluation
# flexure_to writes the report through a temporary file and a rename, so an
# existing report is complete.
report="$OUT/evaluation.json"
if [[ -s "$report" ]]; then
  say "evaluate: $report exists, skipping the solve"
else
  solve evaluate-"$CUTOFF" 300 "last cycle" evaluate --run "$OUT" --geometry export --cutoff "$CUTOFF" --out "$report"
  # Exit codes 2 (does not reproduce the history) and 3 (a motion did not reach
  # its load) still come with a report; the row records both.
  [[ -s "$report" ]] || finish 1 no-evaluation "flexure_to wrote no report (exit $RC), see $LOG.out"
fi

# ---------------------------------------------------------------- 4. the row
# The accounting so far, for the row's CPU-hours. A job cannot see its own final
# record, so this misses the seconds that are still to come.
if command -v sacct >/dev/null 2>&1; then
  jobs="$(cut -f1 "$STEPS" | tail -n +2 | sort -u | paste -sd, -)"
  timeout 60 sacct -P --duplicates -j "$jobs" --format=JobID,State,ElapsedRaw,AllocCPUS,CPUTimeRAW >"$RUN/sacct.txt" 2>&1 ||
    say "sacct failed; the row takes its CPU-hours from steps.tsv"
fi
if [[ ! -s "$RUN/row.json" ]]; then
  dataset_py assemble_row assemble "$RUN" || finish 1 no-row "the row was refused, see the last lines of $LOG.err"
fi

# ---------------------------------------------------------------- 5. the store
# Copied under a temporary name and renamed, so a sample folder in the store is
# always complete.
store_sample() {
  local tmp="$FX_STORE_DIR/.$ID.$JOB-$ATTEMPT" f
  mkdir -p "$tmp/run" || return 1
  # outcome.txt still says "started" here; collect_batch.sh adds the final one.
  find "$RUN" -maxdepth 1 -type f ! -name '.*' ! -name outcome.txt -exec cp -p {} "$tmp/" \; || return 1
  find "$OUT" -maxdepth 1 -type f \( -name '*.json' -o -name '*.yaml' -o -name '*.csv' -o -name '*.md' \) -exec cp -p {} "$tmp/run/" \; || return 1
  # The evaluated snapshot is the newest one; assemble_row checked that.
  f="$(find "$OUT" -maxdepth 1 -name 'cycle_*.npz' -printf '%f\n' | sort | tail -n 1)"
  cp -p "$OUT/to_final.npz" "$OUT/$f" "$tmp/run/" || return 1
  cmp -s "$RUN/row.npz" "$tmp/row.npz" && cmp -s "$RUN/row.json" "$tmp/row.json" || return 1
  if [[ -e "$STORED" ]]; then
    mv "$STORED" "$FX_STORE_DIR/.$ID.incomplete-$JOB-$ATTEMPT" || return 1
  fi
  mv "$tmp" "$STORED"
}
if ! store_sample; then
  finish 1 not-stored "the row exists in $RUN, but copying it to $STORED failed (is the home quota full? see lquota)"
fi
finish 0 row "$CYCLES cycle(s), stopped by $STOPPED; $(du -sh "$STORED" | cut -f1) in the store"
