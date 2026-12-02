#!/usr/bin/env bash
# Submit a list of dataset samples on Euler as one Slurm job array.
#
# Usage (on a login node, from anywhere; takes seconds):
#   bash tools/flexure3d/euler/submit_batch.sh [options] BATCH.json
#
# BATCH.json lists the samples and the job settings; its format is described in
# tools/flexure3d/dataset/sample_spec.py. Every sample is one array task, which
# runs, evaluates and stores it (flexure_job.sh). Samples named under
# "reevaluate" get one more task each, in a second array that starts when the
# first one has ended: it solves symmetric images of their discrete designs.
# With "reuse_runs" the finished runs are copied from an earlier batch's folder in
# the store, and the tasks only evaluate them and write their rows.
#
# Safe to run again with the same file: it submits only what is missing. A
# sample is left out when its row is in the store, when it is still in the
# queue, or when its run ended without a single cycle (submitting it again would
# fail again; see --retry-failed). A run that was interrupted is resumed.
#
# Options:
#   --max-running N  array tasks that may run at the same time (default: the
#                    batch file's max_running)
#   --retry-failed   also submit samples whose run ended without a cycle; they
#                    start afresh
#   --dry-run        run the checks, show what would be submitted, with Slurm's
#                    estimate from sbatch --test-only; create and submit nothing
#   --env FILE       environment file (default: $FLEXURE_ENV_FILE if set, else
#                    ~/.config/flexure3d/euler_env)
#   -h, --help       this text
#
# It first runs check_env.sh and stops if a check fails. Files go to
# $FLEXURE_SCRATCH/<batch>/: one folder per sample, submissions/<UTC time>/ with
# the task list and a copy of the dataset code, logs/ with Slurm's own output,
# and jobs.tsv, which status_batch.sh and collect_batch.sh read. No --account,
# --partition or --constraint is passed: Slurm chooses.

if [ -z "${BASH_VERSION:-}" ]; then
  echo "submit_batch.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=submit_batch.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

readonly MAX_RANKS=16
readonly MAX_TIME_S=14400 # 4 h; a longer job also leaves the short partition
readonly MAX_TASKS=10000  # Euler's MaxArraySize is 15000
TOOLS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
readonly JOB_SCRIPT="$SCRIPT_DIR/flexure_job.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
RETRY_FAILED=0
MAX_RUNNING=""
BATCH_FILE=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --retry-failed)
      RETRY_FAILED=1
      shift
      ;;
    --max-running)
      [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || fx_die "--max-running needs a positive number"
      MAX_RUNNING="$2"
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
    -*)
      usage >&2
      fx_die "unknown option '$1'"
      ;;
    *)
      [[ -z "$BATCH_FILE" ]] || fx_die "give one batch file only"
      BATCH_FILE="$1"
      shift
      ;;
  esac
done
[[ -n "$BATCH_FILE" ]] || {
  usage >&2
  fx_die "give a batch file, for example tools/flexure3d/specs/t03.json"
}
[[ -f "$BATCH_FILE" ]] || fx_die "batch file $BATCH_FILE not found"
BATCH_FILE="$(cd "$(dirname "$BATCH_FILE")" && pwd)/$(basename "$BATCH_FILE")"

# ---------------------------------------------------------------- checks
echo "== check_env.sh"
if ! bash "$SCRIPT_DIR/check_env.sh" --env "$ENV_FILE"; then
  fx_die "check_env.sh reported a failed check (FAIL lines above). Fix it and run this again."
fi
echo

fx_load_env "$ENV_FILE" FLEXURE_ENGIBENCH_DIR FLEXURE_TO_FIXTURES_DIR FIREDRAKE_SIF FLEXURE_SCRATCH FLEXURE_STORE
for var in SBATCH_ACCOUNT SBATCH_PARTITION SBATCH_CONSTRAINT; do
  [[ -z "${!var:-}" ]] || fx_die "$var is set in your shell; sbatch would apply it to every job. Unset it (unset $var) and run this again."
done
for tool in sbatch squeue python3 git date; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "required tool '$tool' not found on PATH (run this on a login node)"
done

# ---------------------------------------------------------------- the batch file
# sample_spec.py needs only the standard library, so the login node's Python can run it.
spec_py() { (cd "$TOOLS_DIR" && PYTHONDONTWRITEBYTECODE=1 python3 -m dataset.sample_spec "$@"); }

INFO="$(spec_py info "$BATCH_FILE")" || fx_die "the batch file was refused (message above)"
BATCH=""
RANKS=""
TIME_LIMIT=""
TIME_LIMIT_S=""
MEM=""
REEVALUATE=""
TRANSFORMS=""
REUSE=""
LOG_SOLVES=0
while IFS=$'\t' read -r name value; do
  case "$name" in
    batch) BATCH="$value" ;;
    ranks) RANKS="$value" ;;
    time_limit) TIME_LIMIT="$value" ;;
    time_limit_s) TIME_LIMIT_S="$value" ;;
    mem_per_rank) MEM="$value" ;;
    max_running) MAX_RUNNING="${MAX_RUNNING:-$value}" ;;
    reevaluate) REEVALUATE="$value" ;;
    transforms) TRANSFORMS="$value" ;;
    reuse_runs) REUSE="$value" ;;
    log_linear_solves) LOG_SOLVES="$value" ;;
  esac
done <<<"$INFO"
[[ "$RANKS" -le "$MAX_RANKS" ]] || fx_die "the batch asks for $RANKS ranks; more than $MAX_RANKS is not agreed"
[[ "$TIME_LIMIT_S" -le "$MAX_TIME_S" ]] || fx_die "the batch asks for $TIME_LIMIT per task; more than $((MAX_TIME_S / 3600)) h is not agreed"
[[ "$TIME_LIMIT_S" -ge 1200 ]] || fx_die "a time limit of $TIME_LIMIT leaves no room for the evaluation; use at least 00:20:00"
fx_batch_root "$BATCH"

S_ID=()
declare -A CUTOFF_OF=() REQUEST_OF=()
LISTING="$(spec_py list "$BATCH_FILE")" || fx_die "the batch file was refused (message above)"
while IFS=$'\t' read -r id cutoff request; do
  S_ID+=("$id")
  CUTOFF_OF["$id"]="$cutoff"
  REQUEST_OF["$id"]="$request"
done <<<"$LISTING"
for dir in "$ROOT" "$STORE"; do
  spec_py verify "$BATCH_FILE" "$dir" || fx_die "the batch file contradicts samples that exist already (message above)"
done

# ---------------------------------------------------------------- what is missing?
# QUEUED: the ids with a task in the queue, one per line. The re-evaluation of
# sample X has the id X.reeval.
QUEUED=$'\n'
if [[ -f "$ROOT/jobs.tsv" ]]; then
  fx_read_jobs "$ROOT/jobs.tsv"
  in_queue="$(fx_queued "${J_JOB[@]}")" || fx_die "squeue failed, so the jobs already in the queue are unknown. Try again in a minute."
  in_queue=$'\n'"$in_queue"$'\n'
  for i in "${!J_JOB[@]}"; do
    if [[ "$in_queue" == *$'\n'"${J_JOB[$i]}"$'\n'* ]]; then
      QUEUED+="${J_ID[$i]}"$'\n'
    fi
  done
fi
is_queued() { [[ "$QUEUED" == *$'\n'"$1"$'\n'* ]]; }

TODO_ID=()
printf '== batch %s: %d sample(s), %s ranks, %s per rank, %s per task\n' "$BATCH" "${#S_ID[@]}" "$RANKS" "$MEM" "$TIME_LIMIT"
for id in "${S_ID[@]}"; do
  word=""
  if [[ -f "$ROOT/$id/outcome.txt" ]]; then
    word="$(cut -f1 "$ROOT/$id/outcome.txt")"
  fi
  if [[ -s "$STORE/$id/row.json" ]]; then
    state="done: the row is in the store"
  elif is_queued "$id"; then
    state="in the queue already"
  elif [[ "$word" == zero-cycles && "$RETRY_FAILED" -eq 0 ]]; then
    state="failed without a cycle: left out (--retry-failed submits it again)"
  else
    TODO_ID+=("$id")
    if [[ -d "$ROOT/$id/run" ]]; then
      state="submit: continue (last outcome: ${word:-none})"
    elif [[ -n "$REUSE" ]]; then
      [[ -s "$FLEXURE_STORE/$REUSE/$id/row.json" && -d "$FLEXURE_STORE/$REUSE/$id/run" ]] ||
        fx_die "reuse_runs: $FLEXURE_STORE/$REUSE/$id holds no finished sample"
      state="submit: new, with the run of batch $REUSE"
    else
      state="submit: new"
    fi
  fi
  printf '   %-22s %s  [%s]\n' "$id" "$state" "${REQUEST_OF[$id]}"
done
[[ ${#TODO_ID[@]} -le "$MAX_TASKS" ]] || fx_die "${#TODO_ID[@]} tasks are more than one array can hold ($MAX_TASKS). Split the batch file."

is_todo() { [[ " ${TODO_ID[*]-} " == *" $1 "* ]]; }
RE_ID=()
for id in $REEVALUATE; do
  if [[ -s "$STORE/$id/reeval.json" ]]; then
    state="done"
  elif is_queued "$id.reeval"; then
    state="in the queue already"
  elif is_todo "$id" || [[ -s "$ROOT/$id/row.json" ]]; then
    RE_ID+=("$id")
    state="submit"
  else
    state="left out: the sample has no row yet"
  fi
  printf '   %-22s re-evaluation (%s): %s\n' "$id" "$TRANSFORMS" "$state"
done
printf '== %d of %d sample(s) to submit, %d re-evaluation(s)\n' "${#TODO_ID[@]}" "${#S_ID[@]}" "${#RE_ID[@]}"
if [[ ${#TODO_ID[@]} -eq 0 && ${#RE_ID[@]} -eq 0 ]]; then
  echo "nothing to submit."
  exit 0
fi

# ---------------------------------------------------------------- the submission folder
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
SUBMISSION="$ROOT/submissions/$STAMP"
JOBS_TSV="$ROOT/jobs.tsv"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "== dry run: nothing is created or submitted"
else
  [[ ! -e "$SUBMISSION" ]] || fx_die "$SUBMISSION exists already; wait a second and run this again"
  mkdir -p "$SUBMISSION/code/dataset" "$ROOT/logs" "$STORE"
  if [[ ${#TODO_ID[@]} -gt 0 ]]; then
    spec_py write "$BATCH_FILE" "$ROOT" "${TODO_ID[@]}" >"$SUBMISSION/samples.txt" ||
      fx_die "the sample folders could not be written (message above); nothing was submitted"
  fi
  if [[ -n "$REUSE" ]]; then
    for id in "${TODO_ID[@]}"; do
      [[ ! -d "$ROOT/$id/run" ]] || continue
      # The records of the jobs that made the run belong to it. The copy gets its
      # name last, so an interrupted one is not taken for a run.
      src="$FLEXURE_STORE/$REUSE/$id"
      rm -rf "$ROOT/$id/.run.copy"
      cp -p "$src"/steps.tsv "$src"/node-*.txt "$src"/container-*.txt "$ROOT/$id/"
      cp -p "$src/submit.txt" "$ROOT/$id/submit-$REUSE.txt"
      cp -rp "$src/run" "$ROOT/$id/.run.copy"
      mv "$ROOT/$id/.run.copy" "$ROOT/$id/run"
    done
  fi
  cp "$TOOLS_DIR"/dataset/*.py "$SUBMISSION/code/dataset/"
  cp "$BATCH_FILE" "$SUBMISSION/batch.json"
  {
    printf 'batch=%s\nsubmitted_utc=%s\n' "$BATCH" "$STAMP"
    printf 'ranks=%s\nmem_per_cpu=%s\ntime_limit=%s\nmax_running=%s\n' "$RANKS" "$MEM" "$TIME_LIMIT" "$MAX_RUNNING"
    printf 'engibench_commit=%s\n' "$(git -C "$SCRIPT_DIR" describe --always --dirty --exclude '*' 2>/dev/null || echo '?')"
    printf 'to_fixtures=%s\n' "$(git --no-optional-locks -C "$FLEXURE_TO_FIXTURES_DIR" describe --tags --always --dirty 2>/dev/null || echo '?')"
    printf 'image=%s\n' "$FIREDRAKE_SIF"
    printf 'log_linear_solves=%s\n' "$LOG_SOLVES"
  } >"$SUBMISSION/submit.txt"
fi

# submit_array MODE DEPENDENCY ID...: one array with a task per id. Sets ARRAY to
# the array's job id.
ARRAY=""
submit_array() {
  local mode="$1" dependency="$2" tasks="$SUBMISSION/$1.tsv" suffix="" time="$TIME_LIMIT" time_s="$TIME_LIMIT_S" i out
  shift 2
  local -a ids=("$@") args envs
  if [[ "$mode" == reeval ]]; then
    suffix=".reeval"
    if [[ "$time_s" -gt 3600 ]]; then # one image takes minutes
      time="01:00:00"
      time_s=3600
    fi
  fi
  args=(--job-name="fx3d-$BATCH$suffix" --array="0-$((${#ids[@]} - 1))%$MAX_RUNNING" --ntasks="$RANKS" --mem-per-cpu="$MEM"
    --time="$time" --output="$ROOT/logs/slurm-%A_%a.out" --error="$ROOT/logs/slurm-%A_%a.err")
  [[ -z "$dependency" ]] || args+=(--dependency="afterany:$dependency")
  envs=(FX_MODE="$mode" FX_SUBMISSION="$SUBMISSION" FX_TASKS="$tasks" FX_BATCH_DIR="$ROOT" FX_STORE_DIR="$STORE"
    FX_TRANSFORMS="$TRANSFORMS" FX_RANKS="$RANKS" FX_TIME_LIMIT_S="$time_s" FX_LOG_SOLVES="$LOG_SOLVES")
  printf -- '-- %s array: %d task(s), at most %s at once: %s\n' "$mode" "${#ids[@]}" "$MAX_RUNNING" "${ids[*]}"
  printf '   command  env'
  printf ' %q' "${envs[@]}" sbatch --export=ALL "${args[@]}" "$JOB_SCRIPT"
  printf '\n'
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '   Slurm estimate (sbatch --test-only, nothing is submitted):\n'
    { env "${envs[@]}" timeout 60 sbatch --export=ALL --test-only "${args[@]}" "$JOB_SCRIPT" 2>&1 || true; } | sed 's/^/     /'
    return 0
  fi
  for i in "${!ids[@]}"; do
    printf '%s\t%s\t%s\n' "$i" "${ids[$i]}" "${CUTOFF_OF[${ids[$i]}]}"
  done >"$tasks"
  if ! out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$JOB_SCRIPT" 2>&1)"; then
    fx_die "sbatch failed for the $mode array: $out"
  fi
  ARRAY="${out%%;*}"
  [[ "$ARRAY" =~ ^[0-9]+$ ]] || fx_die "unexpected sbatch output for the $mode array: $out"
  if [[ ! -f "$JOBS_TSV" ]]; then
    printf 'submitted_utc\tid\tjob_id\tranks\tmem_per_cpu\ttime_limit\tcutoffs\trun_dir\n' >"$JOBS_TSV"
  fi
  for i in "${!ids[@]}"; do
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$STAMP" "${ids[$i]}$suffix" "${ARRAY}_$i" "$RANKS" "$MEM" "$time" \
      "${CUTOFF_OF[${ids[$i]}]}" "$ROOT/${ids[$i]}" >>"$JOBS_TSV"
  done
  printf '%s_array=%s\n' "$mode" "$ARRAY" >>"$SUBMISSION/submit.txt"
  printf '   submitted: array %s\n' "$ARRAY"
}

if [[ ${#TODO_ID[@]} -gt 0 ]]; then
  submit_array sample "" "${TODO_ID[@]}"
fi
if [[ ${#RE_ID[@]} -gt 0 ]]; then
  submit_array reeval "$ARRAY" "${RE_ID[@]}"
fi

echo
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
else
  echo "done. Jobs are listed in $JOBS_TSV."
  echo "Check the queue with: bash $SCRIPT_DIR/status_batch.sh $BATCH"
fi
