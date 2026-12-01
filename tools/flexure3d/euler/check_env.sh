#!/usr/bin/env bash
# Check the flexure3d environment file on Euler (task T00).
#
# Reads the environment file and checks every variable the Euler scripts need:
# the three clones (branch and tag), the Firedrake image, the scratch and
# storage folders, and the optional Slurm settings. It prints one line per
# check. It only reads: it creates, changes and submits nothing. In its output
# paths are written relative to $HOME and $SCRATCH, and the user name is
# replaced by <euler-user>.
#
# Usage (on a login node, takes seconds):
#   bash tools/flexure3d/euler/check_env.sh
#   bash tools/flexure3d/euler/check_env.sh --env FILE
#
# Options:
#   --env FILE   environment file (default: $FLEXURE_ENV_FILE if set, else
#                ~/.config/flexure3d/euler_env)
#   -h, --help   this text
#
# Exit status: 0 if no check failed (warnings allowed), 1 otherwise.

if [ -z "${BASH_VERSION:-}" ]; then
  echo "check_env.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail

readonly FORK_BRANCH="feat/flexure3d"
readonly TO_FIXTURES_TAG="v1.5.2"
readonly IMAGE_REF="firedrakeproject/firedrake:2026.4.2"
readonly T_SHORT=60 # seconds for one external command
readonly REQUIRED_VARS=(
  FLEXURE_ENGIBENCH_DIR
  FLEXURE_TO_FIXTURES_DIR
  FLEXURE_ENGIOPT_DIR
  FIREDRAKE_SIF
  FLEXURE_SCRATCH
  FLEXURE_STORE
)

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

die() {
  printf 'check_env.sh: %s\n' "$*" >&2
  exit 1
}

ENV_FILE="${FLEXURE_ENV_FILE:-${HOME:-}/.config/flexure3d/euler_env}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)
      [[ $# -ge 2 && -n "$2" ]] || die "--env needs a file name"
      ENV_FILE="$2"
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      usage >&2
      die "unknown argument '$1'"
      ;;
  esac
done

# ---------------------------------------------------------------- preconditions
[[ -n "${HOME:-}" && -d "$HOME" ]] || die "HOME is not set or not a directory."
[[ -n "${SCRATCH:-}" ]] || die "SCRATCH is not set. On Euler it is set at login; check 'echo \$SCRATCH' and log in again."
[[ -d "$SCRATCH" ]] || die "SCRATCH ($SCRATCH) does not exist. Log in once more or ask the cluster support."
for tool in git realpath sed stat timeout awk date; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool '$tool' not found on PATH."
done

EUSER="$(id -un)"
[[ -n "$EUSER" ]] || die "could not determine the user name (id -un)."
SCRATCH_R="$(realpath -m "$SCRATCH")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------- helpers
FAILS=0
WARNS=0
ok() { printf 'ok    %s\n' "$*"; }
info() { printf '      %s\n' "$*"; }
warn() {
  printf 'WARN  %s\n' "$*"
  WARNS=$((WARNS + 1))
}
fail() {
  printf 'FAIL  %s\n' "$*"
  FAILS=$((FAILS + 1))
}
section() { printf '\n== %s\n' "$*"; }

git_ro() { git --no-optional-locks -c core.fsmonitor=false "$@"; }

# A path as the user wrote it, with $SCRATCH and $HOME spelled out.
show() {
  local p="$1"
  case "$p" in
    "$SCRATCH" | "$SCRATCH"/*) p="\$SCRATCH${p#"$SCRATCH"}" ;;
    "$HOME" | "$HOME"/*) p="\$HOME${p#"$HOME"}" ;;
  esac
  printf '%s' "$p"
}

under_scratch() {
  local r
  r="$(realpath -m "$1")"
  [[ "$r" == "$SCRATCH_R" || "$r" == "$SCRATCH_R"/* ]]
}

nearest_existing_dir() {
  local p
  p="$(realpath -m "$1")"
  while [[ ! -d "$p" ]]; do p="$(dirname "$p")"; done
  printf '%s' "$p"
}

# ---------------------------------------------------------------- checks
check_env_file() {
  section "environment file"
  if [[ ! -f "$ENV_FILE" ]]; then
    fail "$(show "$ENV_FILE") does not exist. Create it from tools/flexure3d/euler/euler_env.example (see the header of that file)."
    return 1
  fi
  ok "file: $(show "$ENV_FILE")"

  local mode
  mode="$(stat -c '%a' "$ENV_FILE" 2>/dev/null || echo '?')"
  if [[ "$mode" =~ 00$ ]]; then
    ok "permissions: $mode"
  else
    warn "permissions are $mode; make it private: chmod 600 $(show "$ENV_FILE")"
  fi

  if git_ro -C "$(dirname "$ENV_FILE")" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    warn "the file lies inside a git clone; keep it outside every clone so it is never committed (default: ~/.config/flexure3d/euler_env)"
  fi

  local err
  # Read it in a subshell first, so that an error in the file is reported here
  # instead of ending this script.
  # shellcheck source=/dev/null
  if ! err="$( (source "$ENV_FILE") 2>&1 >/dev/null)"; then
    fail "reading the file failed: $(printf '%s\n' "$err" | head -n 3 | tr '\n' ' ')"
    return 1
  fi
  [[ -z "$err" ]] || warn "reading the file printed: $(printf '%s\n' "$err" | head -n 3 | tr '\n' ' ')"
  # shellcheck source=/dev/null
  source "$ENV_FILE"
}

check_variables() {
  section "variables"
  local v decl
  for v in "${REQUIRED_VARS[@]}"; do
    if [[ -z "${!v:-}" ]]; then
      fail "$v is not set or empty"
    elif [[ "${!v}" != /* ]]; then
      fail "$v must be an absolute path, got '${!v}'"
    else
      decl="$(declare -p "$v" 2>/dev/null || true)"
      if [[ "$decl" =~ ^declare\ -[a-zA-Z]*x ]]; then
        ok "$v = $(show "${!v}")"
      else
        warn "$v = $(show "${!v}") is set but not exported; write: export $v=\"...\""
      fi
    fi
  done
}

# check_clone LABEL DIR: the folder exists, is the top of a git clone and is
# not under $SCRATCH. Returns 1 if the clone cannot be inspected further.
check_clone() {
  local label="$1" dir="$2" prefix origin
  if [[ ! -d "$dir" ]]; then
    fail "$label: $(show "$dir") does not exist"
    return 1
  fi
  if ! prefix="$(git_ro -C "$dir" rev-parse --show-prefix 2>/dev/null)"; then
    fail "$label: $(show "$dir") is not a git clone"
    return 1
  fi
  if [[ -n "$prefix" ]]; then
    warn "$label: $(show "$dir") is the subfolder '$prefix' of a clone; point the variable at the clone's top folder"
  fi
  if under_scratch "$dir"; then
    fail "$label: $(show "$dir") is under \$SCRATCH, which is purged after 15 days; clone it into \$HOME instead"
  fi
  origin="$(git_ro -C "$dir" remote get-url origin 2>/dev/null | sed -E 's#(://)[^/@[:space:]]+@#\1#g' || true)"
  ok "$label: $(show "$dir") (origin: ${origin:-none})"
  info "commit: $(git_ro -C "$dir" log -1 --format='%h %cs %s' 2>/dev/null || echo '?')"
}

branch_of() { git_ro -C "$1" symbolic-ref --quiet --short HEAD 2>/dev/null || echo "(detached HEAD)"; }

check_clones() {
  section "clones"
  local d n f branch want have origin

  d="${FLEXURE_ENGIBENCH_DIR:-}"
  if [[ -n "$d" ]] && check_clone "EngiBench fork" "$d"; then
    branch="$(branch_of "$d")"
    if [[ "$branch" == "$FORK_BRANCH" ]]; then
      ok "EngiBench fork: on branch $FORK_BRANCH"
    else
      fail "EngiBench fork: on $branch, expected $FORK_BRANCH (cd $(show "$d") && git switch $FORK_BRANCH)"
    fi
    origin="$(git_ro -C "$d" remote get-url origin 2>/dev/null || true)"
    if [[ "${origin,,}" == *ideallab/engibench* ]]; then
      fail "EngiBench fork: origin is IDEALLab/EngiBench, not your fork"
    fi
    n="$(git_ro -C "$d" status --porcelain 2>/dev/null | wc -l || true)"
    [[ "$n" -eq 0 ]] || warn "EngiBench fork: $n changed or untracked paths (git status)"
    if [[ "$(realpath -m "$SCRIPT_DIR")" != "$(realpath -m "$d")"/* ]]; then
      warn "this script runs from $(show "$SCRIPT_DIR"), not from FLEXURE_ENGIBENCH_DIR"
    fi
  fi

  d="${FLEXURE_TO_FIXTURES_DIR:-}"
  if [[ -n "$d" ]] && check_clone "TO_fixtures" "$d"; then
    want="$(git_ro -C "$d" rev-parse --verify --quiet "refs/tags/$TO_FIXTURES_TAG^{commit}" 2>/dev/null || true)"
    have="$(git_ro -C "$d" rev-parse HEAD 2>/dev/null || true)"
    if [[ -z "$want" ]]; then
      fail "TO_fixtures: tag $TO_FIXTURES_TAG not found (cd $(show "$d") && git fetch --tags)"
    elif [[ "$want" != "$have" ]]; then
      fail "TO_fixtures: HEAD is ${have:0:7}, tag $TO_FIXTURES_TAG is ${want:0:7} (cd $(show "$d") && git switch --detach $TO_FIXTURES_TAG)"
    else
      ok "TO_fixtures: HEAD is tag $TO_FIXTURES_TAG (${have:0:7})"
      branch="$(branch_of "$d")"
      if [[ "$branch" != "(detached HEAD)" ]]; then
        warn "TO_fixtures: on branch $branch; a later pull would move it off the tag (cd $(show "$d") && git switch --detach $TO_FIXTURES_TAG)"
      fi
    fi
    n="$(git_ro -C "$d" status --porcelain --untracked-files=no 2>/dev/null | wc -l || true)"
    [[ "$n" -eq 0 ]] || warn "TO_fixtures: $n tracked files changed (git status)"
    for f in flexure_to/cli.py flexure_to/mpi_rank_cache.sh; do
      [[ -f "$d/$f" ]] || fail "TO_fixtures: $f is missing"
    done
  fi

  d="${FLEXURE_ENGIOPT_DIR:-}"
  if [[ -n "$d" ]] && check_clone "EngiOpt" "$d"; then
    info "branch: $(branch_of "$d")"
    n="$(git_ro -C "$d" status --porcelain 2>/dev/null | wc -l || true)"
    [[ "$n" -eq 0 ]] || warn "EngiOpt: $n changed or untracked paths (git status)"
  fi
}

check_image() {
  section "container image"
  local sif="${FIREDRAKE_SIF:-}" bytes labels
  [[ -n "$sif" ]] || return 0
  if [[ ! -f "$sif" ]]; then
    fail "image $(show "$sif") not found"
    return 0
  fi
  if [[ ! -r "$sif" ]]; then
    fail "image $(show "$sif") is not readable"
    return 0
  fi
  bytes="$(stat -L -c '%s' "$sif" 2>/dev/null || echo 0)"
  ok "image: $(show "$sif") ($(awk -v b="$bytes" 'BEGIN { printf "%.2f", b / 1073741824 }') GiB, modified $(date -r "$sif" '+%Y-%m-%d'))"
  if under_scratch "$sif"; then
    fail "the image is under \$SCRATCH, which is purged after 15 days; copy it to \$HOME/containers and update FIREDRAKE_SIF"
  fi
  if ! command -v apptainer >/dev/null 2>&1; then
    warn "apptainer is not on PATH; image labels not checked"
    return 0
  fi
  labels="$(timeout "$T_SHORT" apptainer inspect --labels "$sif" 2>&1 || true)"
  if grep -qF "$IMAGE_REF" <<<"$labels"; then
    ok "image labels name $IMAGE_REF"
  else
    fail "the image labels do not name $IMAGE_REF; is this the right image? First lines of 'apptainer inspect --labels':"
    printf '%s\n' "$labels" | head -n 5 | sed 's/^/      /' || true
  fi
}

# check_folder LABEL DIR: exists and is writable, or its nearest existing
# parent is writable so that the scripts can create it.
check_folder() {
  local label="$1" dir="$2" parent
  if [[ -d "$dir" ]]; then
    if [[ -w "$dir" ]]; then
      ok "$label: $(show "$dir") exists and is writable"
    else
      fail "$label: $(show "$dir") is not writable"
    fi
  else
    parent="$(nearest_existing_dir "$dir")"
    if [[ -w "$parent" ]]; then
      ok "$label: $(show "$dir") does not exist yet; the scripts create it ($(show "$parent") is writable)"
    else
      fail "$label: $(show "$dir") does not exist and $(show "$parent") is not writable"
    fi
  fi
}

check_storage() {
  section "storage"
  if [[ -n "${FLEXURE_SCRATCH:-}" ]]; then
    under_scratch "$FLEXURE_SCRATCH" ||
      warn "FLEXURE_SCRATCH is not under \$SCRATCH; run directories belong on the scratch file system"
    check_folder "FLEXURE_SCRATCH" "$FLEXURE_SCRATCH"
  fi
  if [[ -n "${FLEXURE_STORE:-}" ]]; then
    if under_scratch "$FLEXURE_STORE"; then
      fail "FLEXURE_STORE is under \$SCRATCH, which is purged after 15 days; finished runs must be kept elsewhere"
    fi
    check_folder "FLEXURE_STORE" "$FLEXURE_STORE"
  fi
}

check_slurm() {
  section "slurm"
  local v
  for v in SLURM_ACCOUNT SLURM_PARTITION; do
    if [[ -n "${!v+x}" && -z "${!v}" ]]; then
      fail "$v is set to an empty string; comment the line out instead"
    fi
  done

  if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    ok "SLURM_ACCOUNT not set: jobs use your default account"
  elif command -v sacctmgr >/dev/null 2>&1; then
    if [[ -n "$(timeout "$T_SHORT" sacctmgr -n -P show assoc where user="$EUSER" account="$SLURM_ACCOUNT" format=Account 2>/dev/null || true)" ]]; then
      ok "SLURM_ACCOUNT: you may submit to it"
    else
      fail "SLURM_ACCOUNT: no association of yours with this account (sacctmgr show assoc where user=\$USER)"
    fi
  else
    warn "sacctmgr is not on PATH; SLURM_ACCOUNT not checked"
  fi

  if [[ -z "${SLURM_PARTITION:-}" ]]; then
    ok "SLURM_PARTITION not set: Slurm assigns the partition"
  elif command -v sinfo >/dev/null 2>&1; then
    if [[ -n "$(timeout "$T_SHORT" sinfo -h -p "$SLURM_PARTITION" -o '%P' 2>/dev/null || true)" ]]; then
      ok "SLURM_PARTITION: $SLURM_PARTITION exists"
    else
      fail "SLURM_PARTITION: no partition named $SLURM_PARTITION (sinfo -s lists them)"
    fi
  else
    warn "sinfo is not on PATH; SLURM_PARTITION not checked"
  fi
}

main() {
  printf 'flexure3d environment check (check_env.sh), %s UTC\n' "$(date -u '+%Y-%m-%d %H:%M')"
  printf 'script commit: %s\n' "$(git_ro -C "$SCRIPT_DIR" log -1 --format='%h %cs' 2>/dev/null || echo '?')"
  if check_env_file; then
    check_variables
    check_clones
    check_image
    check_storage
    check_slurm
  fi
  printf '\n'
  if [[ "$FAILS" -gt 0 ]]; then
    printf 'check_env: %d failed, %d warnings. Fix the FAIL lines and run it again.\n' "$FAILS" "$WARNS"
    return 1
  fi
  printf 'check_env: all checks passed (%d warnings).\n' "$WARNS"
}

ESC_USER="$(printf '%s' "$EUSER" | sed 's/[][\.*^$/]/\\&/g')"
main 2>&1 | sed -e "s/${ESC_USER}/<euler-user>/g"
