#!/usr/bin/env bash
# Pack the small text files of run directories into one archive (task T00).
#
# For every folder given, it packs the small text files (run files, summaries,
# histories, evaluations, batch scripts, Slurm logs) into one .tar.gz, with
# MANIFEST.txt: every file in those folders with its size and date. Large and
# binary files (.npz, meshes, images) stay where they are and appear only in
# the manifest; container homes and JIT caches are summarised in one line
# each. It only reads the folders; the archive is the only file it writes.
#
# Usage (on a login node, takes seconds to minutes):
#   bash tools/flexure3d/euler/pack_small.sh --dry-run OUT.tar.gz DIR...
#   bash tools/flexure3d/euler/pack_small.sh OUT.tar.gz DIR...
#
# Options:
#   --max-size N     largest file packed, in MiB (default: 5)
#   --include GLOB   also pack files whose name matches GLOB, e.g. '*.npz'
#                    (repeatable; the size limit still applies)
#   --dry-run        list what would be packed, write nothing
#   -h, --help       this text
#
# Each folder is stored under its own name, so two folders with the same name
# are refused. OUT must end in .tar.gz and must not exist yet.

if [ -z "${BASH_VERSION:-}" ]; then
  echo "pack_small.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail
umask 077

# Text files worth bringing back, and folders that only hold caches.
NAME_PATTERNS=('*.json' '*.csv' '*.yaml' '*.yml' '*.sbatch' '*.slurm' '*.sh'
  '*.out' '*.err' '*.log' '*.txt' '*.md')
readonly CACHE_DIRS=(container_home tmp xdg pyop2 tsfc .cache .apptainer_cache __pycache__ .git)

usage() { sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

die() {
  printf 'pack_small.sh: %s\n' "$*" >&2
  exit 1
}

MAX_MIB=5
DRY_RUN=0
declare -a ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-size)
      [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || die "--max-size needs a positive integer (MiB)"
      MAX_MIB="$2"
      shift 2
      ;;
    --include)
      [[ $# -ge 2 && -n "$2" && "$2" != */* ]] || die "--include needs a file-name pattern such as '*.npz'"
      NAME_PATTERNS+=("$2")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      usage >&2
      die "unknown option '$1'"
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

# ---------------------------------------------------------------- preconditions
[[ ${#ARGS[@]} -ge 2 ]] || {
  usage >&2
  die "give the archive name and at least one folder"
}
OUT="${ARGS[0]}"
declare -a DIRS=("${ARGS[@]:1}")
for tool in find tar gzip cp mktemp realpath du sort awk grep; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool '$tool' not found on PATH."
done
find . -maxdepth 0 -printf '' >/dev/null 2>&1 || die "this script needs GNU find (option -printf)."

[[ "$OUT" == *.tar.gz ]] || die "the archive name must end in .tar.gz, got '$OUT'"
[[ ! -e "$OUT" ]] || die "'$OUT' exists already; remove it or choose another name"
[[ ! -e "$OUT.partial" ]] || die "'$OUT.partial' exists from an earlier attempt; remove it first"
OUT_DIR="$(dirname "$OUT")"
[[ -d "$OUT_DIR" && -w "$OUT_DIR" ]] || die "cannot write into '$OUT_DIR'"

declare -A SEEN=()
declare -a PARENTS=() BASES=()
for d in "${DIRS[@]}"; do
  [[ -d "$d" ]] || die "'$d' is not a folder"
  real="$(realpath "$d")"
  base="$(basename "$real")"
  [[ -z "${SEEN[$base]:-}" ]] || die "two folders are named '$base'; pack them in separate archives"
  SEEN[$base]=1
  PARENTS+=("$(dirname "$real")")
  BASES+=("$base")
done

MAX_BYTES=$((MAX_MIB * 1048576))

# find expressions: prune cache folders; select packed files.
declare -a PRUNE=() SELECT=()
for name in "${CACHE_DIRS[@]}"; do
  [[ ${#PRUNE[@]} -eq 0 ]] || PRUNE+=(-o)
  PRUNE+=(-name "$name")
done
for pat in "${NAME_PATTERNS[@]}"; do
  [[ ${#SELECT[@]} -eq 0 ]] || SELECT+=(-o)
  SELECT+=(-name "$pat")
done

# list_files PARENT BASE MODE: from inside PARENT, list BASE's files outside
# cache folders. MODE "all" prints size, date and path for the manifest;
# MODE "packed" prints the selected paths, NUL-separated.
list_files() {
  local parent="$1" base="$2" mode="$3"
  if [[ "$mode" == all ]]; then
    (cd "$parent" && find "$base" -type d \( "${PRUNE[@]}" \) -prune -o -type f \
      -printf '%s\t%TY-%Tm-%Td %TH:%TM\t%p\n') | sort -t "$(printf '\t')" -k3
  else
    (cd "$parent" && find "$base" -type d \( "${PRUNE[@]}" \) -prune -o -type f \
      \( "${SELECT[@]}" \) -size "-$((MAX_BYTES + 1))c" -print0)
  fi
}

# cache_summary PARENT BASE: one line per cache folder: path, files, bytes.
cache_summary() {
  local parent="$1" base="$2" dir files bytes
  while IFS= read -r -d '' dir; do
    files="$(cd "$parent" && find "$dir" -type f | wc -l)"
    bytes="$(cd "$parent" && du -sb "$dir" | awk '{ print $1 }')"
    printf '%s\t%s files\t%s\n' "$bytes" "$files" "$dir/ (cache folder, not listed)"
  done < <(cd "$parent" && find "$base" -mindepth 1 -type d \( "${PRUNE[@]}" \) -prune -print0)
}

human() {
  awk -v b="$1" 'BEGIN {
    split("B KiB MiB GiB TiB", u); i = 1
    while (b >= 1024 && i < 5) { b /= 1024; i++ }
    fmt = (i == 1) ? "%d %s" : "%.1f %s"
    printf fmt, b, u[i]
  }'
}

write_manifest() {
  local i total files
  printf 'Manifest written by pack_small.sh on %s UTC.\n' "$(date -u '+%Y-%m-%d %H:%M')"
  printf 'Packed: files matching %s up to %s MiB. Columns: bytes, modified, path.\n' "${NAME_PATTERNS[*]}" "$MAX_MIB"
  for i in "${!BASES[@]}"; do
    total="$(du -sb "${PARENTS[$i]}/${BASES[$i]}" | awk '{ print $1 }')"
    files="$(find "${PARENTS[$i]}/${BASES[$i]}" -type f | wc -l)"
    printf '\n== %s: %s files, %s in total\n' "${BASES[$i]}" "$files" "$(human "$total")"
    list_files "${PARENTS[$i]}" "${BASES[$i]}" all
    cache_summary "${PARENTS[$i]}" "${BASES[$i]}"
  done
}

# ---------------------------------------------------------------- dry run
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "pack_small.sh --dry-run: nothing is written."
  echo "archive: $OUT"
  for i in "${!BASES[@]}"; do
    total="$(du -sb "${PARENTS[$i]}/${BASES[$i]}" | awk '{ print $1 }')"
    n_all="$(find "${PARENTS[$i]}/${BASES[$i]}" -type f | wc -l)"
    n_sel="$(list_files "${PARENTS[$i]}" "${BASES[$i]}" packed | tr -cd '\0' | wc -c)"
    printf '%s: %s files, %s in total; %s would be packed\n' \
      "${PARENTS[$i]}/${BASES[$i]}" "$n_all" "$(human "$total")" "$n_sel"
  done
  echo "first files that would be packed:"
  for i in "${!BASES[@]}"; do
    list_files "${PARENTS[$i]}" "${BASES[$i]}" packed | tr '\0' '\n'
  done | head -n 40 | sed 's/^/  /' || true
  exit 0
fi

# ---------------------------------------------------------------- pack
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/pack_small.XXXXXX")"
trap 'rm -rf "$STAGE" "$OUT.partial"' EXIT

for i in "${!BASES[@]}"; do
  list_files "${PARENTS[$i]}" "${BASES[$i]}" packed |
    (cd "${PARENTS[$i]}" && xargs -0 -r cp --parents -p -t "$STAGE")
done
write_manifest >"$STAGE/MANIFEST.txt"

n_packed="$(find "$STAGE" -type f ! -name MANIFEST.txt | wc -l)"
flagged="$(grep -rIl -i -E 'token|passw|secret|api[_-]?key' "$STAGE" --exclude=MANIFEST.txt || true)"

# Numeric owner 0 keeps the user name out of the archive's file headers.
tar -czf "$OUT.partial" --owner=0 --group=0 --numeric-owner -C "$STAGE" .
mv "$OUT.partial" "$OUT"
trap 'rm -rf "$STAGE"' EXIT

printf 'done: %s (%s files packed, archive %s)\n' "$OUT" "$n_packed" "$(human "$(stat -c '%s' "$OUT")")"
if [[ -n "$flagged" ]]; then
  echo "check these files before copying the archive: they contain a word like token, password, secret or api key:"
  printf '%s\n' "$flagged" | sed "s#^$STAGE/#  #"
fi
