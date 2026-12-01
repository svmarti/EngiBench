#!/usr/bin/env bash
# Collect the results of the T01 jobs into $FLEXURE_STORE and one archive
# (task T01).
#
# For every job in $FLEXURE_SCRATCH/t01/jobs.tsv it
#   - records the size of the job's folder (sizes.tsv) and lists every file in
#     it with its size (listing.txt);
#   - reads the scheduler's accounting for the job and its steps (sacct.txt:
#     submit, eligible, start and end time, elapsed and CPU time, peak memory,
#     node, partition, state; seff.txt if seff exists) and the node's features,
#     which name its CPU type (node_features.txt);
#   - gathers the small text files (input.yaml, submit.txt, steps.tsv,
#     node-*.txt, container-*.txt, the Slurm logs, and from run/ run.yaml,
#     summary.json, history.csv, every evaluation*.json and the other JSON
#     files), plus run/to_final.npz and the newest run/cycle_*.npz;
#   - keeps a copy in $FLEXURE_STORE/t01/<job folder>/, with the newest three
#     cycle_*.npz instead of one (the keep rule of task T01).
# Then it packs everything gathered, with jobs.tsv, status.log and sizes.tsv,
# into one archive with pack_small.sh. The job folders on $SCRATCH are only
# read; they stay until the scratch purge.
#
# Usage (on a login node, after the jobs have finished; takes a minute):
#   bash tools/flexure3d/euler/collect_t01.sh [--dry-run] [--partial] [--out FILE] [--env FILE]
#
# Options:
#   --out FILE  archive to write (default: ~/T01_results.tar.gz); must not exist
#   --partial   collect although some jobs are still queued or running
#   --dry-run   list the jobs, their folders and sizes; write nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "collect_t01.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail
umask 077

FX_SCRIPT=collect_t01.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

readonly TEXT_PATTERNS=('*.yaml' '*.yml' '*.csv' '*.json' '*.txt' '*.tsv' '*.md' '*.out' '*.err' '*.log')
readonly SKIP_DIRS=(container_home tmp)
readonly MAX_TEXT_BYTES=$((5 * 1048576)) # larger logs are cut to their first and last lines
readonly KEEP_CYCLES=3

usage() { sed -n '2,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

DRY_RUN=0
PARTIAL=0
OUT="${HOME:-}/T01_results.tar.gz"
ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --partial)
      PARTIAL=1
      shift
      ;;
    --out)
      [[ $# -ge 2 && -n "$2" ]] || fx_die "--out needs a file name"
      OUT="$2"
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
    *)
      usage >&2
      fx_die "unknown argument '$1'"
      ;;
  esac
done

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH FLEXURE_STORE
for tool in sacct squeue find du awk sort tar gzip cp mktemp; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "required tool '$tool' not found on PATH (run this on a login node)"
done
[[ "$OUT" == *.tar.gz ]] || fx_die "the archive name must end in .tar.gz, got '$OUT'"
if [[ -e "$OUT" ]]; then
  msg="$OUT exists already. Remove it (rm $OUT) or pass --out with another name."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    fx_warn "$msg"
  else
    fx_die "$msg"
  fi
fi

ROOT="$FLEXURE_SCRATCH/t01"
STORE="$FLEXURE_STORE/t01"
fx_read_jobs "$ROOT/jobs.tsv"

mapfile -t QUEUED < <(fx_queued "${J_JOB[@]}")
if [[ ${#QUEUED[@]} -gt 0 ]]; then
  if [[ "$PARTIAL" -eq 1 ]]; then
    fx_warn "still in the queue, collected as they are now: ${QUEUED[*]}"
  else
    fx_die "jobs still queued or running: ${QUEUED[*]}. Wait until status_t01.sh shows none, or pass --partial."
  fi
fi

STEP_FIELDS="$(fx_sacct_fields JobID JobName Partition State ExitCode Reason Submit Eligible Start End Elapsed ElapsedRaw \
  Timelimit Planned Reserved AllocCPUS NCPUS NNodes NodeList TotalCPU UserCPU SystemCPU CPUTimeRAW MaxRSS MaxRSSTask \
  AveRSS MaxVMSize ReqMem ReqTRES AllocTRES Restarts)"
[[ -n "$STEP_FIELDS" ]] || fx_die "sacct --helpformat returned no fields"

# ---------------------------------------------------------------- helpers
bytes_of() { du -sb "$1" 2>/dev/null | awk '{ print $1 }'; }
sum_sizes() { awk '{ s += $1 } END { printf "%d\n", s }'; }
newest_cycles() { # DIR N: the N newest cycle_*.npz in DIR, newest first
  { find "$1" -maxdepth 1 -name 'cycle_*.npz' -printf '%f\n' 2>/dev/null | sort -r | head -n "$2"; } || true
}

# text_files DIR: relative paths of the small text files below DIR, skipping
# container homes and JIT caches, NUL-separated.
text_files() {
  local -a prune=() select=()
  local name
  for name in "${SKIP_DIRS[@]}"; do
    [[ ${#prune[@]} -eq 0 ]] || prune+=(-o)
    prune+=(-name "$name")
  done
  for name in "${TEXT_PATTERNS[@]}"; do
    [[ ${#select[@]} -eq 0 ]] || select+=(-o)
    select+=(-name "$name")
  done
  (cd "$1" && find . -mindepth 1 -type d \( "${prune[@]}" \) -prune -o -type f \( "${select[@]}" \) -printf '%P\0')
}

# size_row ID JOB DIR: one line of sizes.tsv.
size_row() {
  local id="$1" job="$2" dir="$3" files bytes run_files=0 run_bytes=0 cyc_n=0 cyc_b=0 final_b=0
  if [[ ! -d "$dir" ]]; then
    printf '%s\t%s\t%s\tmissing\t\t\t\t\t\t\n' "$id" "$job" "$(basename "$dir")"
    return 0
  fi
  files="$(find "$dir" -type f | wc -l)"
  bytes="$(bytes_of "$dir")"
  if [[ -d "$dir/run" ]]; then
    run_files="$(find "$dir/run" -type f | wc -l)"
    run_bytes="$(bytes_of "$dir/run")"
    cyc_n="$(find "$dir/run" -maxdepth 1 -name 'cycle_*.npz' | wc -l)"
    cyc_b="$(find "$dir/run" -maxdepth 1 -name 'cycle_*.npz' -printf '%s\n' | sum_sizes)"
    if [[ -f "$dir/run/to_final.npz" ]]; then
      final_b="$(stat -c '%s' "$dir/run/to_final.npz")"
    fi
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "$job" "$(basename "$dir")" "$files" "$bytes" \
    "$run_files" "$run_bytes" "$cyc_n" "$cyc_b" "$final_b"
}
SIZE_HEADER=$'id\tjob_id\tfolder\tfiles\tbytes\trun_files\trun_bytes\tcycle_npz\tcycle_npz_bytes\tto_final_bytes'

# ---------------------------------------------------------------- dry run
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "collect_t01.sh --dry-run: nothing is written."
  echo "archive would be: $OUT"
  echo "store would be:   $STORE/<folder>/"
  printf '%s\n' "$SIZE_HEADER"
  for i in "${!J_JOB[@]}"; do
    size_row "${J_ID[$i]}" "${J_JOB[$i]}" "${J_RUNDIR[$i]}"
  done
  exit 0
fi

# ---------------------------------------------------------------- gather
STAGE="$(mktemp -d "$ROOT/.collect.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
A="$STAGE/T01"
mkdir -p "$A" "$STORE"
printf '%s\n' "$SIZE_HEADER" >"$A/sizes.tsv"

collect_one() { # ID JOB DIR
  local id="$1" job="$2" dir="$3" name a s rel f node nodes
  name="$(basename "$dir")"
  a="$A/$name"
  s="$STORE/$name"
  mkdir -p "$a"
  size_row "$id" "$job" "$dir" >>"$A/sizes.tsv"

  # Accounting: the allocation line and the step lines (CPU time and memory
  # are only in the step lines).
  sacct -P -j "$job" --format="$STEP_FIELDS" >"$a/sacct.txt" 2>&1 || true
  if command -v seff >/dev/null 2>&1; then
    seff "$job" >"$a/seff.txt" 2>&1 || true
  fi
  nodes="$(sacct -X -n -P -j "$job" --format=NodeList 2>/dev/null | head -n 1 || true)"
  : >"$a/node_features.txt"
  if command -v scontrol >/dev/null 2>&1 && [[ -n "$nodes" && "$nodes" != "None assigned" ]]; then
    for node in $(scontrol show hostnames "$nodes" 2>/dev/null || true); do
      {
        printf '%s ' "$node"
        scontrol show node "$node" 2>/dev/null | grep -oE '(ActiveFeatures|CPUTot|RealMemory)=[^ ]*' | tr '\n' ' ' || true
        printf '\n'
      } >>"$a/node_features.txt"
    done
  fi

  if [[ ! -d "$dir" ]]; then
    echo "missing: $dir (purged or never created)" >"$a/MISSING.txt"
  else
    (cd "$dir" && find . -type f -printf '%s\t%TY-%Tm-%Td %TH:%TM\t%P\n' | sort -t "$(printf '\t')" -k3) >"$a/listing.txt"
    while IFS= read -r -d '' rel; do
      mkdir -p "$a/$(dirname "$rel")"
      if [[ "$(stat -c '%s' "$dir/$rel")" -le "$MAX_TEXT_BYTES" ]]; then
        cp -p "$dir/$rel" "$a/$rel"
      else
        { head -n 200 "$dir/$rel" && echo "[... cut by collect_t01.sh ...]" && tail -n 2000 "$dir/$rel"; } >"$a/$rel.headtail.txt"
      fi
    done < <(text_files "$dir")
    if [[ -d "$dir/run" ]]; then
      mkdir -p "$a/run"
      [[ ! -f "$dir/run/to_final.npz" ]] || cp -p "$dir/run/to_final.npz" "$a/run/"
      f="$(newest_cycles "$dir/run" 1)"
      [[ -z "$f" ]] || cp -p "$dir/run/$f" "$a/run/"
    fi
  fi

  # The store: everything gathered, the newest three snapshots, full logs.
  mkdir -p "$s"
  cp -pr "$a/." "$s/"
  if [[ -d "$dir/run" ]]; then
    while IFS= read -r f; do
      [[ -z "$f" ]] || cp -p "$dir/run/$f" "$s/run/"
    done < <(newest_cycles "$dir/run" "$KEEP_CYCLES")
  fi
  if [[ -d "$dir" ]]; then
    find "$dir" -maxdepth 1 -type f -name 'slurm-*' -exec cp -p {} "$s/" \;
  fi
  printf '  %-6s job %-10s %s\n' "$id" "$job" "$name"
}

echo "== collecting ${#J_JOB[@]} job(s) from $ROOT"
for i in "${!J_JOB[@]}"; do
  collect_one "${J_ID[$i]}" "${J_JOB[$i]}" "${J_RUNDIR[$i]}"
done

cp -p "$ROOT/jobs.tsv" "$A/"
[[ ! -f "$ROOT/status.log" ]] || cp -p "$ROOT/status.log" "$A/"
{
  printf 'collected %s by collect_t01.sh (commit %s)\n' "$(fx_now)" "$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
  if command -v lquota >/dev/null 2>&1; then
    lquota 2>&1 || true
  fi
  printf 'store %s: %s\n' "$STORE" "$(du -sh "$STORE" 2>/dev/null | cut -f1)"
} >"$A/collect.txt"
cp -p "$A/jobs.tsv" "$A/sizes.tsv" "$A/collect.txt" "$STORE/"
[[ ! -f "$A/status.log" ]] || cp -p "$A/status.log" "$STORE/"

echo "== packing"
bash "$SCRIPT_DIR/pack_small.sh" --max-size 20 --include '*.npz' --include '*.tsv' "$OUT" "$A"
echo
column -t -s "$(printf '\t')" "$A/sizes.tsv" 2>/dev/null || cat "$A/sizes.tsv"
echo
echo "kept in $STORE ($(du -sh "$STORE" | cut -f1))"
echo "archive: $OUT"
