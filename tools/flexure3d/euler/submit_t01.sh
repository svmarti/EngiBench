#!/usr/bin/env bash
# Submit the jobs of task T01 on Euler: the smoke job, the seven timing runs,
# or the container spike.
#
# Usage (on a login node, from anywhere; takes seconds):
#   bash tools/flexure3d/euler/submit_t01.sh [--dry-run] [--env FILE] MODE
#
# Modes:
#   smoke   one job: TO_fixtures' examples/fast (n = 10, one cycle) on 1 rank
#           through mpiexec, then its evaluation; about 10 minutes
#   full    the seven runs of tools/flexure3d/runs/t01/matrix.tsv, all
#           submitted at once; each job runs the optimisation and then its
#           evaluations (flexure_job.sh)
#   spike   one job: Part B, flexure_to through EngiBench's container runner
#           (spike_job.sh, container_spike.py)
#
# Options:
#   --dry-run   run the checks and print what would be created and submitted,
#               with Slurm's estimate from sbatch --test-only (which submits
#               nothing); create and submit nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text
#
# It first runs check_env.sh and stops if a check fails. Each job gets a new
# folder $FLEXURE_SCRATCH/t01/<id>-<UTC time>/ holding input.yaml (the run
# file) and submit.txt (what was submitted); the job writes its logs there.
# Every submitted job is appended to $FLEXURE_SCRATCH/t01/jobs.tsv, which
# status_t01.sh and collect_t01.sh read. No --account, --partition or
# --constraint is passed: Slurm chooses.

if [ -z "${BASH_VERSION:-}" ]; then
  echo "submit_t01.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

FX_SCRIPT=submit_t01.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

readonly MATRIX_DIR="$SCRIPT_DIR/../runs/t01"
readonly MATRIX="$MATRIX_DIR/matrix.tsv"
readonly SMOKE_TIME="01:00:00"
readonly SPIKE_RANKS=4
readonly SPIKE_TIME="04:00:00"
readonly MEM_PER_CPU_DEFAULT="6G"

usage() { sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

DRY_RUN=0
MODE=""
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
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
    smoke | full | spike)
      [[ -z "$MODE" ]] || fx_die "give one mode only"
      MODE="$1"
      shift
      ;;
    *)
      usage >&2
      fx_die "unknown argument '$1'"
      ;;
  esac
done
[[ -n "$MODE" ]] || {
  usage >&2
  fx_die "give a mode: smoke, full or spike"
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
if [[ "$DRY_RUN" -eq 0 ]]; then
  command -v sbatch >/dev/null 2>&1 || fx_die "sbatch not found: run this on a login node"
fi
for tool in sha256sum git date; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "required tool '$tool' not found on PATH"
done

ROOT="$FLEXURE_SCRATCH/t01"
JOBS_TSV="$ROOT/jobs.tsv"
STAMP="$(date -u '+%Y%m%dT%H%M%SZ')"
ENGIBENCH_COMMIT="$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
TOF_DESCRIBE="$(git --no-optional-locks -C "$FLEXURE_TO_FIXTURES_DIR" describe --tags --always --dirty 2>/dev/null || echo '?')"

# ---------------------------------------------------------------- one job
# submit_one ID SCRIPT RUN_FILE RANKS MEM TIME CUTOFFS
submit_one() {
  local id="$1" script="$2" run_file="$3" ranks="$4" mem="$5" time="$6" cutoffs="$7"
  local dir="$ROOT/$id-$STAMP" job out
  local -a args=(--job-name="fx3d-t01-$id" --ntasks="$ranks" --mem-per-cpu="$mem" --time="$time"
    --output="$dir/slurm-%x-%j.out" --error="$dir/slurm-%x-%j.err")
  local -a envs=(FX_ID="$id" FX_RUN_DIR="$dir" FX_RANKS="$ranks" FX_CUTOFFS="$cutoffs")

  [[ ! -e "$dir" ]] || fx_die "$dir exists already; wait a second and run this again"
  if [[ -n "$run_file" ]]; then
    [[ -f "$run_file" ]] || fx_die "run file $run_file not found"
  fi

  printf -- '-- %s: %s rank(s), %s per rank, time limit %s, cutoffs %s\n' "$id" "$ranks" "$mem" "$time" "${cutoffs:--}"
  printf '   folder   %s\n' "$dir"
  [[ -z "$run_file" ]] || printf '   run file %s\n' "$run_file"
  printf '   command  env %s sbatch --export=ALL %s %s\n' "${envs[*]}" "${args[*]}" "$script"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if command -v sbatch >/dev/null 2>&1; then
      printf '   Slurm estimate (sbatch --test-only, nothing is submitted):\n'
      { env "${envs[@]}" timeout 60 sbatch --export=ALL --test-only "${args[@]}" "$script" 2>&1 || true; } | sed 's/^/     /'
    fi
    return 0
  fi

  mkdir -p "$dir"
  [[ -z "$run_file" ]] || cp "$run_file" "$dir/input.yaml"
  {
    printf 'id=%s\nmode=%s\nsubmitted_utc=%s\n' "$id" "$MODE" "$STAMP"
    printf 'ranks=%s\nmem_per_cpu=%s\ntime_limit=%s\ncutoffs=%s\n' "$ranks" "$mem" "$time" "$cutoffs"
    if [[ -n "$run_file" ]]; then
      printf 'run_file=%s\nrun_file_sha256=%s\n' "$run_file" "$(sha256sum "$run_file" | cut -d' ' -f1)"
    fi
    printf 'job_script=%s\njob_script_sha256=%s\n' "$script" "$(sha256sum "$script" | cut -d' ' -f1)"
    printf 'engibench_commit=%s\nto_fixtures=%s\nimage=%s\n' "$ENGIBENCH_COMMIT" "$TOF_DESCRIBE" "$FIREDRAKE_SIF"
  } >"$dir/submit.txt"

  if ! out="$(env "${envs[@]}" sbatch --parsable --export=ALL "${args[@]}" "$script" 2>&1)"; then
    fx_die "sbatch failed for $id: $out"
  fi
  job="${out%%;*}"
  [[ "$job" =~ ^[0-9]+$ ]] || fx_die "unexpected sbatch output for $id: $out"
  printf 'job_id=%s\n' "$job" >>"$dir/submit.txt"
  if [[ ! -f "$JOBS_TSV" ]]; then
    printf 'submitted_utc\tid\tjob_id\tranks\tmem_per_cpu\ttime_limit\tcutoffs\trun_dir\n' >"$JOBS_TSV"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$STAMP" "$id" "$job" "$ranks" "$mem" "$time" "${cutoffs:--}" "$dir" >>"$JOBS_TSV"
  printf '   submitted: job %s\n' "$job"
}

# ---------------------------------------------------------------- modes
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "== $MODE, dry run: nothing is created or submitted"
else
  echo "== $MODE: submitting"
  mkdir -p "$ROOT"
fi

case "$MODE" in
  smoke)
    submit_one smoke "$SCRIPT_DIR/flexure_job.sh" "$FLEXURE_TO_FIXTURES_DIR/examples/fast/run.yaml" \
      1 "$MEM_PER_CPU_DEFAULT" "$SMOKE_TIME" "0.5"
    ;;
  full)
    [[ -f "$MATRIX" ]] || fx_die "matrix $MATRIX not found"
    # Read and check every line before submitting anything.
    declare -a M_LINES=()
    while read -r -u 3 id file ranks mem time cuts rest; do
      if [[ -z "$id" || "$id" == \#* ]]; then
        continue
      fi
      [[ -z "${rest:-}" && -n "${cuts:-}" ]] || fx_die "matrix line for $id: expected 6 columns"
      [[ -f "$MATRIX_DIR/$file" ]] || fx_die "matrix line for $id: run file $file not found"
      [[ "$ranks" =~ ^[1-9][0-9]*$ && "$ranks" -le 16 ]] || fx_die "matrix line for $id: ranks must be 1 to 16 (task brief)"
      [[ "$mem" =~ ^[1-9][0-9]*[MG]$ ]] || fx_die "matrix line for $id: memory per rank must look like 6G, got $mem"
      [[ "$time" =~ ^([0-9]{1,2}):([0-5][0-9]):([0-5][0-9])$ ]] || fx_die "matrix line for $id: time limit must be HH:MM:SS, got $time"
      secs=$((10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]}))
      [[ "$secs" -le 28800 ]] || fx_die "matrix line for $id: time limit must be at most 08:00:00 (task brief), got $time"
      M_LINES+=("$id $file $ranks $mem $time ${cuts//,/ }")
    done 3<"$MATRIX"
    [[ ${#M_LINES[@]} -eq 7 ]] || fx_warn "the matrix holds ${#M_LINES[@]} runs, not 7"
    for line in "${M_LINES[@]}"; do
      read -r id file ranks mem time cuts <<<"$line"
      submit_one "$id" "$SCRIPT_DIR/flexure_job.sh" "$MATRIX_DIR/$file" "$ranks" "$mem" "$time" "$cuts"
    done
    ;;
  spike)
    submit_one spike "$SCRIPT_DIR/spike_job.sh" "" "$SPIKE_RANKS" "$MEM_PER_CPU_DEFAULT" "$SPIKE_TIME" ""
    ;;
esac

echo
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry run done: nothing was submitted."
else
  echo "done. Jobs are listed in $JOBS_TSV."
  echo "Check the queue with: bash $SCRIPT_DIR/status_t01.sh"
fi
