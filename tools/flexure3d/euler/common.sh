# shellcheck shell=bash
# Shared helpers for the flexure3d login-node scripts (submit, status, collect).
# Sourced, not run. Needs bash. The batch job scripts do not use it, so a job
# that Slurm requeues runs exactly the code it was submitted with.

# fx_die MESSAGE: print "<script>: MESSAGE" to stderr and exit 1.
fx_die() {
  printf '%s: %s\n' "${FX_SCRIPT:-flexure3d}" "$*" >&2
  exit 1
}

fx_warn() { printf '%s: warning: %s\n' "${FX_SCRIPT:-flexure3d}" "$*" >&2; }

fx_now() { date -u '+%Y-%m-%d %H:%M:%S UTC'; }

# fx_load_env FILE VAR...: source the environment file and check that every
# named variable is set to an absolute path. The file is first sourced in a
# subshell, so a syntax error is reported instead of half-applied.
fx_load_env() {
  local file="$1" var err
  shift
  [[ -f "$file" ]] || fx_die "environment file $file not found. Create it from tools/flexure3d/euler/euler_env.example (see check_env.sh)."
  # shellcheck source=/dev/null
  if ! err="$( (set +eu && source "$file") 2>&1 >/dev/null)" || [[ -n "$err" ]]; then
    fx_die "sourcing $file failed or printed errors: ${err:-exit status non-zero}"
  fi
  set +u
  # shellcheck source=/dev/null
  source "$file"
  set -u
  for var in "$@"; do
    [[ -n "${!var:-}" ]] || fx_die "$var is not set in $file"
    [[ "${!var}" == /* ]] || fx_die "$var must be an absolute path, got '${!var}'"
  done
}

# fx_batch_root NAME: set ROOT and STORE, the folders of a batch below
# $FLEXURE_SCRATCH and $FLEXURE_STORE. Call it after fx_load_env.
fx_batch_root() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && "$1" != logs ]] || fx_die "'$1' is not a batch name. Give the name from the batch file, for example t03."
  # shellcheck disable=SC2034 # used by the sourcing script
  ROOT="$FLEXURE_SCRATCH/$1"
  # shellcheck disable=SC2034
  STORE="$FLEXURE_STORE/$1"
}

# fx_stage_code DIR: copy the dataset package into DIR, with the two modules of the
# problem package that it uses. `cd DIR && python3 -m dataset.<module>` then works
# without EngiBench's dependencies, which neither the login nodes nor the container
# have: the package engibench in DIR is empty apart from these two modules.
fx_stage_code() {
  local dir="$1" tools model=engibench/problems/flexure3d/model package
  tools="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  mkdir -p "$dir/dataset" "$dir/$model"
  cp "$tools"/dataset/*.py "$dir/dataset/"
  cp "$tools/../../$model/settings.py" "$tools/../../$model/symmetry.py" "$dir/$model/"
  for package in engibench engibench/problems engibench/problems/flexure3d "$model"; do
    : >"$dir/$package/__init__.py"
  done
}

# fx_read_jobs FILE: fill the arrays J_ID, J_JOB, J_RUNDIR from jobs.tsv
# (columns: submitted_utc id job_id ranks mem_per_cpu time_limit cutoffs run_dir).
# Every array task has its own line, with its job id in the form 123_4. A sample
# that was submitted again has several lines with the same id and folder.
fx_read_jobs() {
  local file="$1" submitted id job dir
  J_ID=()
  J_JOB=()
  J_RUNDIR=()
  [[ -f "$file" ]] || fx_die "$file not found: nothing has been submitted for this batch yet"
  while IFS=$'\t' read -r submitted id job _ _ _ _ dir; do
    if [[ "$submitted" == submitted_utc || -z "$submitted" ]]; then
      continue
    fi
    J_ID+=("$id")
    J_JOB+=("$job")
    J_RUNDIR+=("$dir")
  done <"$file"
  [[ ${#J_JOB[@]} -gt 0 ]] || fx_die "$file lists no jobs"
}

# fx_sacct_fields FIELD...: print the comma-separated subset of FIELDs that
# this sacct knows (an unknown field makes sacct refuse the whole query).
fx_sacct_fields() {
  local known f out=""
  known=" $(sacct --helpformat 2>/dev/null | tr -s ' \t\n' ' ') "
  for f in "$@"; do
    if [[ "${known,,}" == *" ${f,,} "* ]]; then
      out+="${out:+,}$f"
    fi
  done
  printf '%s\n' "$out"
}

# fx_arrays_in_queue: print the job ids of the flexure3d jobs and job arrays that are
# still in the queue, in the form 123:456 of a Slurm dependency. Returns 1 if the queue
# cannot be read.
fx_arrays_in_queue() {
  local queue
  queue="$(squeue -h -u "$(id -un)" -o '%F %j')" || return 1
  awk '$2 ~ /^fx3d-/ && !seen[$1]++ { out = out (out == "" ? "" : ":") $1 } END { print out }' <<<"$queue"
}

# fx_queued JOBID...: print the given job ids that are still in the queue.
# Returns 1 if the queue cannot be read. "Not in the queue" must never be a
# guess: two jobs would then work in the same folder.
fx_queued() {
  local ids=" $* " queue j
  # -r prints every array task on a line of its own, as 123_4.
  queue="$(squeue -h -r -u "$(id -un)" -o '%i')" || return 1
  while read -r j; do
    if [[ -n "$j" && "$ids" == *" $j "* ]]; then
      printf '%s\n' "$j"
    fi
  done <<<"$queue"
  return 0
}
