#!/usr/bin/env bash
# Submit dataset samples on Euler as one Slurm job array.
#
# Usage (on a login node, from anywhere; takes seconds):
#   bash tools/flexure3d/euler/submit_batch.sh [options] BATCH.json...
#
# BATCH.json lists the samples and the job settings; its format is described in
# tools/flexure3d/dataset/sample_spec.py. Every sample is one array task, which
# runs, evaluates and stores it (flexure_job.sh). Samples named under
# "reevaluate" get one more task each, in a second array that starts when the
# first one has ended: it solves symmetric images of their discrete designs.
# With "reuse_runs" the finished runs are copied from an earlier batch's folder in
# the store, and the tasks only evaluate them and write their rows.
#
# Several batch files make one array, in the order given, so one limit of running
# tasks applies to all of them. They need the same job settings. Each batch keeps
# its own folder and its own jobs.tsv, and can be checked and collected alone.
# If an array of an earlier submission is still in the queue, the new one waits
# until it has ended, so that the limit also holds over several submissions.
#
# Safe to run again with the same files: it submits only what is missing. A
# sample is left out when its row is in the store, when it is still in the
# queue, or when its run ended without a single cycle (submitting it again would
# fail again; see --retry-failed). A run that was interrupted is resumed.
#
# Options:
#   --max-running N  array tasks that may run at the same time (default: the
#                    max_running of the batch files)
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
# the task list and a copy of the dataset code, and jobs.tsv, which status_batch.sh
# and collect_batch.sh read. Slurm's own output goes to $FLEXURE_SCRATCH/logs/. No
# --account, --partition or --constraint is passed: Slurm chooses.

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
readonly JOB_SCRIPT="$SCRIPT_DIR/flexure_job.sh"

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
RETRY_FAILED=0
MAX_RUNNING=""
BATCH_FILES=()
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
      [[ -f "$1" ]] || fx_die "batch file $1 not found"
      BATCH_FILES+=("$(cd "$(dirname "$1")" && pwd)/$(basename "$1")")
      shift
      ;;
  esac
done
[[ ${#BATCH_FILES[@]} -gt 0 ]] || {
  usage >&2
  fx_die "give a batch file, for example tools/flexure3d/specs/block002.json"
}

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
for tool in sbatch squeue python3 git date mktemp; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "required tool '$tool' not found on PATH (run this on a login node)"
done

# ---------------------------------------------------------------- the batch files
# sample_spec.py needs only the standard library, so the login node's Python can run it.
CODE="$(mktemp -d)"
trap 'rm -rf "$CODE"' EXIT
fx_stage_code "$CODE"
spec_py() { (cd "$CODE" && PYTHONDONTWRITEBYTECODE=1 python3 -m dataset.sample_spec "$@"); }

# The job settings, which all files must share.
RANKS=""
TIME_LIMIT=""
TIME_LIMIT_S=""
MEM=""
BATCH_MAX_RUNNING=""
TRANSFORMS=""
LOG_SOLVES=""
# The batches, and what is missing in them: parallel lists of the batch and the id.
BATCHES=()
TODO_BATCH=()
TODO_ID=()
RE_BATCH=()
RE_ID=()
declare -A CUTOFF_OF=() REUSE_OF=()

# same VARIABLE VALUE FILE: set a job setting, or stop if an earlier file has another one.
same() {
  if [[ ${#BATCHES[@]} -eq 0 ]]; then
    printf -v "$1" '%s' "$2"
  elif [[ "${!1}" != "$2" ]]; then
    fx_die "$(basename "$3") and the files before it have different job settings (${!1} and $2), so they cannot share one array. Submit them one after the other."
  fi
}

# read_batch FILE: print the state of every sample and add what is missing to the lists.
read_batch() {
  local file="$1" info listing name value batch="" reevaluate="" reuse="" queued=$'\n' in_queue dir id cutoff request word state i
  local -a ids=() missing=() again=()
  local -A request_of=()
  info="$(spec_py info "$file")" || fx_die "the batch file was refused (message above)"
  while IFS=$'\t' read -r name value; do
    case "$name" in
      batch) batch="$value" ;;
      ranks) same RANKS "$value" "$file" ;;
      time_limit) same TIME_LIMIT "$value" "$file" ;;
      time_limit_s) same TIME_LIMIT_S "$value" "$file" ;;
      mem_per_rank) same MEM "$value" "$file" ;;
      max_running) same BATCH_MAX_RUNNING "$value" "$file" ;;
      transforms) same TRANSFORMS "$value" "$file" ;;
      log_linear_solves) same LOG_SOLVES "$value" "$file" ;;
      reevaluate) reevaluate="$value" ;;
      reuse_runs) reuse="$value" ;;
    esac
  done <<<"$info"
  [[ "$RANKS" -le "$MAX_RANKS" ]] || fx_die "the batch asks for $RANKS ranks; more than $MAX_RANKS is not agreed"
  [[ "$TIME_LIMIT_S" -le "$MAX_TIME_S" ]] || fx_die "the batch asks for $TIME_LIMIT per task; more than $((MAX_TIME_S / 3600)) h is not agreed"
  [[ "$TIME_LIMIT_S" -ge 1200 ]] || fx_die "a time limit of $TIME_LIMIT leaves no room for the evaluation; use at least 00:20:00"
  [[ " ${BATCHES[*]-} " != *" $batch "* ]] || fx_die "batch $batch is given twice"
  fx_batch_root "$batch"

  listing="$(spec_py list "$file")" || fx_die "the batch file was refused (message above)"
  while IFS=$'\t' read -r id cutoff request; do
    ids+=("$id")
    CUTOFF_OF["$batch/$id"]="$cutoff"
    request_of["$id"]="$request"
  done <<<"$listing"
  for dir in "$ROOT" "$STORE"; do
    spec_py verify "$file" "$dir" || fx_die "the batch file contradicts samples that exist already (message above)"
  done

  # queued: the ids with a task in the queue, one per line. The re-evaluation of
  # sample X has the id X.reeval.
  if [[ -f "$ROOT/jobs.tsv" ]]; then
    fx_read_jobs "$ROOT/jobs.tsv"
    in_queue="$(fx_queued "${J_JOB[@]}")" || fx_die "squeue failed, so the jobs already in the queue are unknown. Try again in a minute."
    in_queue=$'\n'"$in_queue"$'\n'
    for i in "${!J_JOB[@]}"; do
      if [[ "$in_queue" == *$'\n'"${J_JOB[$i]}"$'\n'* ]]; then
        queued+="${J_ID[$i]}"$'\n'
      fi
    done
  fi

  printf '== batch %s: %d sample(s), %s ranks, %s per rank, %s per task\n' "$batch" "${#ids[@]}" "$RANKS" "$MEM" "$TIME_LIMIT"
  for id in "${ids[@]}"; do
    word=""
    if [[ -f "$ROOT/$id/outcome.txt" ]]; then
      word="$(cut -f1 "$ROOT/$id/outcome.txt")"
    fi
    if [[ -s "$STORE/$id/row.json" ]]; then
      state="done: the row is in the store"
    elif [[ "$queued" == *$'\n'"$id"$'\n'* ]]; then
      state="in the queue already"
    elif [[ "$word" == zero-cycles && "$RETRY_FAILED" -eq 0 ]]; then
      state="failed without a cycle: left out (--retry-failed submits it again)"
    else
      missing+=("$id")
      if [[ -d "$ROOT/$id/run" ]]; then
        state="submit: continue (last outcome: ${word:-none})"
      elif [[ -n "$reuse" ]]; then
        [[ -s "$FLEXURE_STORE/$reuse/$id/row.json" && -d "$FLEXURE_STORE/$reuse/$id/run" ]] ||
          fx_die "reuse_runs: $FLEXURE_STORE/$reuse/$id holds no finished sample"
        state="submit: new, with the run of batch $reuse"
      else
        state="submit: new"
      fi
    fi
    printf '   %-28s %s  [%s]\n' "$id" "$state" "${request_of[$id]}"
  done
  for id in $reevaluate; do
    if [[ -s "$STORE/$id/reeval.json" ]]; then
      state="done"
    elif [[ "$queued" == *$'\n'"$id.reeval"$'\n'* ]]; then
      state="in the queue already"
    elif [[ " ${missing[*]-} " == *" $id "* || -s "$ROOT/$id/row.json" ]]; then
      again+=("$id")
      state="submit"
    else
      state="left out: the sample has no row yet"
    fi
    printf '   %-28s re-evaluation (%s): %s\n' "$id" "$TRANSFORMS" "$state"
  done
  printf '== %s: %d of %d sample(s) to submit, %d re-evaluation(s)\n' "$batch" "${#missing[@]}" "${#ids[@]}" "${#again[@]}"

  BATCHES+=("$batch")
  REUSE_OF["$batch"]="$reuse"
  for id in "${missing[@]}"; do
    TODO_BATCH+=("$batch")
    TODO_ID+=("$id")
  done
  for id in "${again[@]}"; do
    RE_BATCH+=("$batch")
    RE_ID+=("$id")
  done
}
for file in "${BATCH_FILES[@]}"; do
  read_batch "$file"
done
MAX_RUNNING="${MAX_RUNNING:-$BATCH_MAX_RUNNING}"
[[ ${#TODO_ID[@]} -le "$MAX_TASKS" ]] || fx_die "${#TODO_ID[@]} tasks are more than one array can hold ($MAX_TASKS). Give fewer batch files."
if [[ ${#TODO_ID[@]} -eq 0 && ${#RE_ID[@]} -eq 0 ]]; then
  echo "nothing to submit."
  exit 0
fi
EARLIER="$(fx_arrays_in_queue)" || fx_die "squeue failed, so the jobs already in the queue are unknown. Try again in a minute."

# ---------------------------------------------------------------- the submission folders
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"

# prepare_batch BATCH FILE: the batch's submission folder and the folders of its samples.
prepare_batch() {
  local batch="$1" file="$2" reuse="${REUSE_OF[$1]}" submission i id src
  local -a ids=()
  fx_batch_root "$batch"
  submission="$ROOT/submissions/$STAMP"
  for i in "${!TODO_ID[@]}"; do
    [[ "${TODO_BATCH[$i]}" != "$batch" ]] || ids+=("${TODO_ID[$i]}")
  done
  [[ ! -e "$submission" ]] || fx_die "$submission exists already; wait a second and run this again"
  mkdir -p "$submission/code" "$STORE"
  if [[ ${#ids[@]} -gt 0 ]]; then
    spec_py write "$file" "$ROOT" "${ids[@]}" >"$submission/samples.txt" ||
      fx_die "the sample folders could not be written (message above); nothing was submitted"
  fi
  if [[ -n "$reuse" ]]; then
    for id in "${ids[@]}"; do
      [[ ! -d "$ROOT/$id/run" ]] || continue
      # The records of the jobs that made the run belong to it. The copy gets its
      # name last, so an interrupted one is not taken for a run.
      src="$FLEXURE_STORE/$reuse/$id"
      rm -rf "$ROOT/$id/.run.copy"
      cp -p "$src"/steps.tsv "$src"/node-*.txt "$src"/container-*.txt "$ROOT/$id/"
      cp -p "$src/submit.txt" "$ROOT/$id/submit-$reuse.txt"
      cp -rp "$src/run" "$ROOT/$id/.run.copy"
      mv "$ROOT/$id/.run.copy" "$ROOT/$id/run"
    done
  fi
  fx_stage_code "$submission/code"
  cp "$file" "$submission/batch.json"
  {
    printf 'batch=%s\nsubmitted_utc=%s\n' "$batch" "$STAMP"
    printf 'ranks=%s\nmem_per_cpu=%s\ntime_limit=%s\nmax_running=%s\n' "$RANKS" "$MEM" "$TIME_LIMIT" "$MAX_RUNNING"
    printf 'engibench_commit=%s\n' "$(git -C "$SCRIPT_DIR" describe --always --dirty --exclude '*' 2>/dev/null || echo '?')"
    printf 'to_fixtures=%s\n' "$(git --no-optional-locks -C "$FLEXURE_TO_FIXTURES_DIR" describe --tags --always --dirty 2>/dev/null || echo '?')"
    printf 'image=%s\n' "$FIREDRAKE_SIF"
    printf 'log_linear_solves=%s\n' "$LOG_SOLVES"
  } >"$submission/submit.txt"
}
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "== dry run: nothing is created or submitted"
else
  mkdir -p "$FLEXURE_SCRATCH/logs"
  for i in "${!BATCHES[@]}"; do
    prepare_batch "${BATCHES[$i]}" "${BATCH_FILES[$i]}"
  done
fi

# submit_array MODE DEPENDENCY: one array for the samples or for the re-evaluations, after
# the arrays in DEPENDENCY (a list with colons) have ended. Sets ARRAY to its job id.
ARRAY=""
submit_array() {
  local mode="$1" dependency="$2" suffix="" time="$TIME_LIMIT" time_s="$TIME_LIMIT_S" name="${BATCHES[0]}" batch id tasks i k out
  local -a ids batches args envs
  if [[ "$mode" == sample ]]; then
    ids=("${TODO_ID[@]}")
    batches=("${TODO_BATCH[@]}")
  else
    ids=("${RE_ID[@]}")
    batches=("${RE_BATCH[@]}")
    suffix=".reeval"
    if [[ "$time_s" -gt 3600 ]]; then # one image takes minutes
      time="01:00:00"
      time_s=3600
    fi
  fi
  [[ ${#BATCHES[@]} -eq 1 ]] || name+="-and-$((${#BATCHES[@]} - 1))-more"
  tasks="$FLEXURE_SCRATCH/${BATCHES[0]}/submissions/$STAMP/$mode.tsv"
  args=(--job-name="fx3d-$name$suffix" --array="0-$((${#ids[@]} - 1))%$MAX_RUNNING" --ntasks="$RANKS" --mem-per-cpu="$MEM"
    --time="$time" --output="$FLEXURE_SCRATCH/logs/slurm-%A_%a.out" --error="$FLEXURE_SCRATCH/logs/slurm-%A_%a.err")
  [[ -z "$dependency" ]] || args+=(--dependency="afterany:$dependency")
  envs=(FX_MODE="$mode" FX_STAMP="$STAMP" FX_TASKS="$tasks" FX_TRANSFORMS="$TRANSFORMS" FX_RANKS="$RANKS"
    FX_TIME_LIMIT_S="$time_s" FX_LOG_SOLVES="$LOG_SOLVES")
  printf -- '-- %s array: %d task(s) of %d batch(es), at most %s at once: %s ... %s\n' "$mode" "${#ids[@]}" "${#BATCHES[@]}" \
    "$MAX_RUNNING" "${ids[0]}" "${ids[-1]}"
  [[ -z "$dependency" ]] || printf '   starts when these arrays have ended: %s\n' "${dependency//:/ }"
  printf '   command  env'
  printf ' %q' "${envs[@]}" sbatch --export=ALL "${args[@]}" "$JOB_SCRIPT"
  printf '\n'
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '   Slurm estimate (sbatch --test-only, nothing is submitted):\n'
    { env "${envs[@]}" timeout 60 sbatch --export=ALL --test-only "${args[@]}" "$JOB_SCRIPT" 2>&1 || true; } | sed 's/^/     /'
    return 0
  fi
  for i in "${!ids[@]}"; do
    printf '%s\t%s\t%s\t%s\n' "$i" "${batches[$i]}" "${ids[$i]}" "${CUTOFF_OF[${batches[$i]}/${ids[$i]}]}"
  done >"$tasks"
  if ! out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$JOB_SCRIPT" 2>&1)"; then
    fx_die "sbatch failed for the $mode array: $out"
  fi
  ARRAY="${out%%;*}"
  [[ "$ARRAY" =~ ^[0-9]+$ ]] || fx_die "unexpected sbatch output for the $mode array: $out"
  for k in "${!BATCHES[@]}"; do
    batch="${BATCHES[$k]}"
    fx_batch_root "$batch"
    if [[ ! -f "$ROOT/jobs.tsv" ]]; then
      printf 'submitted_utc\tid\tjob_id\tranks\tmem_per_cpu\ttime_limit\tcutoffs\trun_dir\n' >"$ROOT/jobs.tsv"
    fi
    for i in "${!ids[@]}"; do
      id="${ids[$i]}"
      [[ "${batches[$i]}" != "$batch" ]] || printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$id$suffix" "${ARRAY}_$i" \
        "$RANKS" "$MEM" "$time" "${CUTOFF_OF[$batch/$id]}" "$ROOT/$id"
    done >>"$ROOT/jobs.tsv"
    printf '%s_array=%s\n' "$mode" "$ARRAY" >>"$ROOT/submissions/$STAMP/submit.txt"
    [[ "$k" -eq 0 ]] || cp "$tasks" "$ROOT/submissions/$STAMP/$mode.tsv"
  done
  printf '   submitted: array %s\n' "$ARRAY"
}

if [[ ${#TODO_ID[@]} -gt 0 ]]; then
  submit_array sample "$EARLIER"
fi
if [[ ${#RE_ID[@]} -gt 0 ]]; then
  submit_array reeval "${ARRAY:-$EARLIER}"
fi

echo
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
else
  echo "done. Check the queue with: bash $SCRIPT_DIR/status_batch.sh --short ${BATCHES[*]}"
fi
