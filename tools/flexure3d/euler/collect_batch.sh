#!/usr/bin/env bash
# Collect the results of a batch into one archive.
#
# The jobs have already copied every finished sample to $FLEXURE_STORE. For
# every sample in $FLEXURE_SCRATCH/<batch>/jobs.tsv this script
#   - records the size of its folder (sizes.tsv) and lists every file in it
#     with its size (listing.txt);
#   - reads the scheduler's final accounting of all its jobs and their steps
#     (sacct_final.txt: submit, eligible, start and end time, elapsed and CPU
#     time, peak memory, node, state; seff.txt if seff exists) and the features
#     of their nodes, which name the CPU type (node_features.txt);
#   - gathers the small text files, Slurm's own log files, the row, the solved
#     copies of the discrete design, run/to_final.npz and the newest
#     run/cycle_*.npz;
#   - adds the final accounting and the complete job logs to the sample's folder
#     in the store, if it is there. A sample without a row is only put into the
#     archive.
# Then it packs everything gathered, with jobs.tsv, status.log and sizes.tsv,
# with pack_small.sh. The folders on $SCRATCH are only read; they stay until the
# scratch purge.
#
# Usage (on a login node, after the jobs have finished; takes a minute):
#   bash tools/flexure3d/euler/collect_batch.sh [options] BATCH
#
# BATCH is the name in the batch file, for example t03. Only its own jobs must have
# finished: other batches of the same job array may still be running.
#
# Options:
#   --out FILE  archive to write (default: ~/<batch>_results.tar.gz); must not exist
#   --partial   collect although some jobs are still queued or running
#   --no-snapshots
#               leave flexure_to's densities out (run/to_final.npz, run/cycle_*.npz,
#               and the solved copies of the discrete design, which repeat the one
#               in the row). The archive then has the rows, the text files and the
#               accounting. The evaluated snapshots stay in the store
#   --dry-run   list the samples, their folders and sizes; write nothing
#   --env FILE  environment file (default: $FLEXURE_ENV_FILE if set, else
#               ~/.config/flexure3d/euler_env)
#   -h, --help  this text

if [ -z "${BASH_VERSION:-}" ]; then
  echo "collect_batch.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail
umask 077

FX_SCRIPT=collect_batch.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

readonly TEXT_PATTERNS=('*.yaml' '*.yml' '*.csv' '*.json' '*.txt' '*.tsv' '*.md' '*.out' '*.err' '*.log')
readonly SKIP_DIRS=(container_home tmp)
readonly MAX_TEXT_BYTES=$((5 * 1048576)) # larger logs are cut to their first and last lines

# The help text is the comment block at the top of this file.
usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"; }

DRY_RUN=0
PARTIAL=0
SNAPSHOTS=1
OUT=""
BATCH=""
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
    --no-snapshots)
      SNAPSHOTS=0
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
    -*)
      usage >&2
      fx_die "unknown option '$1'"
      ;;
    *)
      [[ -z "$BATCH" ]] || fx_die "give one batch name only"
      BATCH="$1"
      shift
      ;;
  esac
done
[[ -n "$BATCH" ]] || {
  usage >&2
  fx_die "give a batch name, for example t03"
}

fx_load_env "$ENV_FILE" FLEXURE_SCRATCH FLEXURE_STORE
for tool in sacct squeue find du awk sort tar gzip cp mktemp; do
  command -v "$tool" >/dev/null 2>&1 || fx_die "required tool '$tool' not found on PATH (run this on a login node)"
done
fx_batch_root "$BATCH"
OUT="${OUT:-$HOME/${BATCH}_results.tar.gz}"
[[ "$OUT" == *.tar.gz ]] || fx_die "the archive name must end in .tar.gz, got '$OUT'"
if [[ -e "$OUT" ]]; then
  msg="$OUT exists already. Remove it (rm $OUT) or pass --out with another name."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    fx_warn "$msg"
  else
    fx_die "$msg"
  fi
fi
fx_read_jobs "$ROOT/jobs.tsv"

in_queue="$(fx_queued "${J_JOB[@]}")" || fx_die "squeue failed, so it is unknown whether jobs are still running. Try again in a minute."
in_queue="$(paste -sd' ' - <<<"$in_queue")"
if [[ -n "$in_queue" ]]; then
  if [[ "$PARTIAL" -eq 1 ]]; then
    fx_warn "still in the queue, collected as they are now: $in_queue"
  else
    fx_die "still queued or running: $in_queue. Wait until status_batch.sh $BATCH shows none, or pass --partial."
  fi
fi

STEP_FIELDS="$(fx_sacct_fields JobID JobIDRaw JobName Partition State ExitCode Reason Submit Eligible Start End Elapsed ElapsedRaw \
  Timelimit Planned Reserved AllocCPUS NCPUS NNodes NodeList TotalCPU UserCPU SystemCPU CPUTimeRAW MaxRSS MaxRSSTask \
  AveRSS MaxVMSize ReqMem ReqTRES AllocTRES Restarts)"
[[ -n "$STEP_FIELDS" ]] || fx_die "sacct --helpformat returned no fields"

# ---------------------------------------------------------------- samples and their jobs
# A re-evaluation ("B1.reeval") works in the folder of its sample, so it is
# collected with it. S_JOBS holds the job ids of a sample, separated by spaces.
S_ID=()
declare -A S_JOBS=() S_DIR=()
for i in "${!J_ID[@]}"; do
  id="${J_ID[$i]%.reeval}"
  if [[ -z "${S_DIR[$id]:-}" ]]; then
    S_ID+=("$id")
    S_DIR["$id"]="${J_RUNDIR[$i]}"
  fi
  S_JOBS["$id"]+="${S_JOBS[$id]:+ }${J_JOB[$i]}"
done

# ---------------------------------------------------------------- helpers
bytes_of() { du -sb "$1" 2>/dev/null | awk '{ print $1 }'; }
sum_sizes() { awk '{ s += $1 } END { printf "%d\n", s }'; }
newest_cycle() { { find "$1" -maxdepth 1 -name 'cycle_*.npz' -printf '%f\n' 2>/dev/null | sort | tail -n 1; } || true; }
outcome_of() { # DIR: the first word of outcome.txt
  if [[ -f "$1/outcome.txt" ]]; then
    cut -f1 "$1/outcome.txt"
  else
    echo "not-started"
  fi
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

# size_row ID: one line of sizes.tsv.
size_row() {
  local id="$1" dir="${S_DIR[$1]}" files bytes cyc_n=0 cyc_b=0 stored=0 stored_files=0
  if [[ ! -d "$dir" ]]; then
    printf '%s\t%s\tmissing\t\t\t\t\t\t\n' "$id" "${S_JOBS[$id]// /,}"
    return 0
  fi
  files="$(find "$dir" -type f | wc -l)"
  bytes="$(bytes_of "$dir")"
  if [[ -d "$dir/run" ]]; then
    cyc_n="$(find "$dir/run" -maxdepth 1 -name 'cycle_*.npz' | wc -l)"
    cyc_b="$(find "$dir/run" -maxdepth 1 -name 'cycle_*.npz' -printf '%s\n' | sum_sizes)"
  fi
  if [[ -d "$STORE/$id" ]]; then
    stored="$(bytes_of "$STORE/$id")"
    stored_files="$(find "$STORE/$id" -type f | wc -l)"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$id" "${S_JOBS[$id]// /,}" "$(outcome_of "$dir")" "$files" "$bytes" \
    "$cyc_n" "$cyc_b" "$stored_files" "$stored"
}
SIZE_HEADER=$'id\tjobs\toutcome\tfiles\tbytes\tcycle_npz\tcycle_npz_bytes\tstore_files\tstore_bytes'

# ---------------------------------------------------------------- dry run
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "collect_batch.sh --dry-run: nothing is written."
  echo "archive would be: $OUT"
  echo "store:            $STORE/<sample>/"
  printf '%s\n' "$SIZE_HEADER"
  for id in "${S_ID[@]}"; do
    size_row "$id"
  done
  exit 0
fi

# ---------------------------------------------------------------- gather
STAGE="$(mktemp -d "$ROOT/.collect.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
A="$STAGE/$BATCH"
mkdir -p "$A/submissions"
printf '%s\n' "$SIZE_HEADER" >"$A/sizes.tsv"

collect_one() { # ID
  local id="$1" dir="${S_DIR[$1]}" a="$A/$1" jobs="${S_JOBS[$1]}" job rel f node arrays
  mkdir -p "$a"
  size_row "$id" >>"$A/sizes.tsv"

  # Accounting: the allocation line and the step lines (CPU time and memory
  # are only in the step lines). --duplicates keeps the record of every start
  # of a requeued job.
  sacct -P --duplicates -j "${jobs// /,}" --format="$STEP_FIELDS" >"$a/sacct_final.txt" 2>&1 || true
  if command -v seff >/dev/null 2>&1; then
    for job in $jobs; do
      seff "$job" 2>&1 || true
    done >"$a/seff.txt"
  fi
  : >"$a/node_features.txt"
  if command -v scontrol >/dev/null 2>&1; then
    while read -r node; do
      if [[ -n "$node" && "$node" != "None assigned" ]]; then
        {
          printf '%s ' "$node"
          scontrol show node "$node" 2>/dev/null | grep -oE '(ActiveFeatures|CPUTot|RealMemory)=[^ ]*' | tr '\n' ' ' || true
          printf '\n'
        } >>"$a/node_features.txt"
      fi
    done < <({ sacct -X -n -P --duplicates -j "${jobs// /,}" --format=NodeList 2>/dev/null || true; } | sort -u)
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
        { head -n 200 "$dir/$rel" && echo "[... cut by collect_batch.sh ...]" && tail -n 2000 "$dir/$rel"; } >"$a/$rel.headtail.txt"
      fi
    done < <(text_files "$dir")
    arrays=(row.npz)
    if [[ "$SNAPSHOTS" -eq 1 ]]; then
      arrays+=(plain/design_discrete.npz "$dir"/reeval/*/design_discrete.npz run/to_final.npz "run/$(newest_cycle "$dir/run")")
    fi
    for f in "${arrays[@]}"; do
      f="${f#"$dir"/}"
      if [[ -f "$dir/$f" ]]; then
        mkdir -p "$a/$(dirname "$f")"
        cp -p "$dir/$f" "$a/$f"
      fi
    done
  fi
  # Slurm's own messages (time limit, out of memory, cancelled) go to these files.
  for job in $jobs; do
    for f in "$FLEXURE_SCRATCH/logs/slurm-$job".out "$FLEXURE_SCRATCH/logs/slurm-$job".err; do
      [[ ! -f "$f" ]] || cp -p "$f" "$a/"
    done
  done

  if [[ -d "$STORE/$id" ]]; then
    for f in sacct_final.txt seff.txt node_features.txt outcome.txt; do
      [[ ! -f "$a/$f" ]] || cp -p "$a/$f" "$STORE/$id/"
    done
    find "$a" -maxdepth 1 -type f \( -name 'job-*' -o -name 'slurm-*' \) -exec cp -p {} "$STORE/$id/" \;
  fi
  printf '  %-28s %-14s jobs %s\n' "$id" "$(outcome_of "$dir")" "${jobs// /, }"
}

echo "== collecting ${#S_ID[@]} sample(s) from $ROOT"
for id in "${S_ID[@]}"; do
  collect_one "$id"
done

cp -p "$ROOT/jobs.tsv" "$A/"
[[ ! -f "$ROOT/status.log" ]] || cp -p "$ROOT/status.log" "$A/"
for dir in "$ROOT"/submissions/*/; do
  [[ -d "$dir" ]] || continue
  mkdir -p "$A/submissions/$(basename "$dir")"
  find "$dir" -maxdepth 1 -type f -exec cp -p {} "$A/submissions/$(basename "$dir")/" \;
done
{
  printf 'collected %s by collect_batch.sh (commit %s)\n' "$(fx_now)" "$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
  if command -v lquota >/dev/null 2>&1; then
    lquota 2>&1 || true
  fi
  printf 'store %s: %s\n' "$STORE" "$(du -sh "$STORE" 2>/dev/null | cut -f1)"
} >"$A/collect.txt"
if [[ -d "$STORE" ]]; then
  cp -p "$A/jobs.tsv" "$A/sizes.tsv" "$A/collect.txt" "$STORE/"
fi

echo "== packing"
bash "$SCRIPT_DIR/pack_small.sh" --max-size 20 --include '*.npz' --include '*.tsv' "$OUT" "$A"
echo
column -t -s "$(printf '\t')" "$A/sizes.tsv" 2>/dev/null || cat "$A/sizes.tsv"
echo
echo "archive: $OUT"
