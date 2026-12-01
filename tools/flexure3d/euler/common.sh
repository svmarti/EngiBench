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

# fx_read_jobs FILE: fill the arrays J_ID, J_JOB, J_RUNDIR from jobs.tsv
# (columns: submitted_utc id job_id ranks mem_per_cpu time_limit cutoffs run_dir).
fx_read_jobs() {
  local file="$1" submitted id job dir
  J_ID=()
  J_JOB=()
  J_RUNDIR=()
  [[ -f "$file" ]] || fx_die "$file not found: no job has been submitted with submit_t01.sh yet"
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

# fx_queued JOBID...: print the given job ids that are still in the queue.
fx_queued() {
  local ids=" $* "
  { squeue -h -u "$(id -un)" -o '%A' 2>/dev/null || true; } | while read -r j; do
    # The leading digits are the job id (an array task prints as 123_4).
    if [[ "$j" =~ ^([0-9]+) && "$ids" == *" ${BASH_REMATCH[1]} "* ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}"
    fi
  done
  return 0
}
