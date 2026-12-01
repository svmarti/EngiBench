#!/usr/bin/env bash
# Read-only inventory of the Euler environment for the flexure3d problem (task T00).
#
# Collects tool versions, Slurm accounts and limits, storage and quotas,
# container images, existing clones, batch scripts and git reachability into
# one text file. It submits no jobs and changes nothing; the only file it
# writes is the report. In the report the user name is replaced by
# <euler-user>. It never prints the environment wholesale, tokens or the
# contents of credential files, and strips credentials from git URLs.
#
# Usage (from anywhere; run it on a login node, it takes a few minutes):
#   bash tools/flexure3d/euler/inventory.sh --dry-run   # show what it would do
#   bash tools/flexure3d/euler/inventory.sh             # write ~/T00_inventory.txt
#
# Options:
#   --out FILE   report file (default: $HOME/T00_inventory.txt, overwritten)
#   --depth N    directory levels searched below $HOME, $SCRATCH and project
#                storage for images, clones and batch scripts (default: 4)
#   --dry-run    print the plan and the search roots, run nothing
#   -h, --help   this text
#
# Needs: bash, coreutils (timeout), GNU find, sed, awk. $HOME and $SCRATCH must
# be set and exist (both are set by default on Euler).

if [ -z "${BASH_VERSION:-}" ]; then
  echo "inventory.sh: run it with bash: bash $0" >&2
  exit 1
fi
set -euo pipefail
umask 077

readonly INVENTORY_VERSION=1
readonly T_SHORT=60 # seconds for an ordinary probe
readonly T_FIND=120 # seconds for one directory search; results so far are kept

# Public upstream repositories the later tasks need. The fork's URL is taken
# from this clone's own `origin`, so no account name is written here.
readonly TO_FIXTURES_SLUG="IDEALLab/TO_fixtures"
readonly TO_FIXTURES_TAG="v1.5.2"
readonly ENGIOPT_SLUG="IDEALLab/EngiOpt"
readonly FORK_BRANCH="feat/flexure3d"
readonly CLONE_NAME_RE='engibench|to_fixtures|engiopt|flexure'

usage() { sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

die() {
  printf 'inventory.sh: %s\n' "$*" >&2
  exit 1
}

OUT=""
DEPTH=4
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      [[ $# -ge 2 && -n "$2" ]] || die "--out needs a file name"
      OUT="$2"
      shift 2
      ;;
    --depth)
      [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || die "--depth needs a positive integer"
      DEPTH="$2"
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
    *)
      usage >&2
      die "unknown argument '$1'"
      ;;
  esac
done

# ---------------------------------------------------------------- preconditions
[[ -n "${HOME:-}" ]] || die "HOME is not set."
[[ -d "$HOME" ]] || die "HOME ($HOME) is not a directory."
[[ -n "${SCRATCH:-}" ]] || die "SCRATCH is not set. On Euler it is set at login; check 'echo \$SCRATCH' and log in again."
[[ -d "$SCRATCH" ]] || die "SCRATCH ($SCRATCH) does not exist. Log in once more or ask the cluster support."
for tool in timeout find sed awk sort git; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool '$tool' not found on PATH."
done
find "$HOME" -maxdepth 0 -writable >/dev/null 2>&1 || die "this script needs GNU find (option -writable)."

EUSER="$(id -un)"
[[ -n "$EUSER" ]] || die "could not determine the user name (id -un)."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HOME/T00_inventory.txt}"
OUT_DIR="$(dirname "$OUT")"
[[ -d "$OUT_DIR" && -w "$OUT_DIR" ]] || die "cannot write the report into '$OUT_DIR'."

# Fork URL from this clone's origin, credentials stripped; overridable.
strip_credentials() { sed -E 's#(://)[^/@[:space:]]+@#\1#g'; }
ORIGIN_URL="$(git -C "$SCRIPT_DIR" remote get-url origin 2>/dev/null | strip_credentials || true)"
FORK_URL="${FLEXURE_FORK_URL:-$ORIGIN_URL}"
FORK_SLUG="$(printf '%s\n' "$FORK_URL" | sed -nE 's#^.*github\.com[:/]+([^/]+/[^/]+)$#\1#p' | sed -E 's#\.git$##')"

# Search roots: home, scratch and any writable project or work storage.
declare -a STORE_DIRS=()
find_store_dirs() {
  local base group
  local -a groups=()
  read -r -a groups <<<"$(id -Gn 2>/dev/null || true)"
  for base in /cluster/project /cluster/work; do
    [[ -d "$base" ]] || continue
    for group in ${groups[@]+"${groups[@]}"}; do
      [[ -d "$base/$group" ]] && STORE_DIRS+=("$base/$group")
    done
    while IFS= read -r dir; do
      STORE_DIRS+=("$dir")
    done < <(timeout "$T_SHORT" find "$base" -mindepth 1 -maxdepth 1 -type d -writable 2>/dev/null || true)
  done
  if [[ ${#STORE_DIRS[@]} -gt 0 ]]; then
    mapfile -t STORE_DIRS < <(printf '%s\n' "${STORE_DIRS[@]}" | sort -u)
  fi
}
find_store_dirs
declare -a ROOTS=("$HOME" "$SCRATCH" ${STORE_DIRS[@]+"${STORE_DIRS[@]}"})

if [[ $DRY_RUN -eq 1 ]]; then
  cat <<EOF
inventory.sh --dry-run: nothing is run, nothing is written.

Report file:      $OUT
Search depth:     $DEPTH
Search roots:
$(printf '  %s\n' "${ROOTS[@]}")
Fork for git ls-remote: ${FORK_SLUG:-<not found: set FLEXURE_FORK_URL>}

Sections the real run writes:
  1  host and tools        apptainer/singularity, Slurm, git, python3 (+numpy, scipy, yaml)
  2  accounts and shares   my_share_info, sacctmgr user/assoc/qos, sshare
  3  Slurm limits          scontrol show config (array and submit limits), partitions, node types
  4  recent jobs           sacct for this user, last 120 days, allocation lines only
  5  storage               \$HOME, \$SCRATCH, lquota, df, project/work storage
  6  container images      *.sif files with size and date, apptainer labels, apptainer cache
  7  clones                git repositories; EngiBench, TO_fixtures, EngiOpt in detail
  8  batch scripts         *.sbatch and *.slurm near the clones, by name only
  9  git reachability      git ls-remote to the fork, TO_fixtures, EngiOpt: https anonymous,
                           https with your credentials, ssh (no prompts)
EOF
  exit 0
fi

# ---------------------------------------------------------------- helpers
exec 3>&2 # progress messages go to the terminal, not into the report
progress() { printf '[inventory] %s\n' "$*" >&3; }
have() { command -v "$1" >/dev/null 2>&1; }
section() {
  printf '\n===== %s =====\n' "$1"
  progress "$1"
}
kv() { printf '%-28s %s\n' "$1:" "$2"; }

# probe LABEL CMD [ARG...]: run CMD under a timeout, print its output, never abort.
probe() {
  local label="$1"
  shift
  printf -- '\n--- %s\n$ %s\n' "$label" "$*"
  if ! have "$1"; then
    printf '[not available: %s]\n' "$1"
    return 0
  fi
  local rc=0
  timeout "$T_SHORT" "$@" </dev/null 2>&1 || rc=$?
  if [[ $rc -eq 124 ]]; then
    printf '[timed out after %ss]\n' "$T_SHORT"
  elif [[ $rc -ne 0 ]]; then
    printf '[exit %d]\n' "$rc"
  fi
  return 0
}

# limit N: pass the first N lines and say how many were cut.
limit() {
  awk -v n="$1" 'NR <= n { print } END { if (NR > n) printf "[... %d more lines cut]\n", NR - n }'
}

# find_in ROOT MAXDEPTH FIND-EXPRESSION...: find with common pruning and a timeout.
find_in() {
  local root="$1" maxdepth="$2" rc=0
  shift 2
  timeout "$T_FIND" find "$root" -maxdepth "$maxdepth" \
    \( -name .git -o -name node_modules -o -name .cache -o -name .local -o -name .conda \
    -o -name venv -o -name .venv -o -name site-packages -o -name __pycache__ \) -prune -o \
    "$@" -print 2>/dev/null || rc=$?
  if [[ $rc -eq 124 ]]; then
    printf '[search below %s timed out after %ss; results are incomplete]\n' "$root" "$T_FIND" >&2
  fi
  return 0
}

git_ro() { git --no-optional-locks -c core.fsmonitor=false "$@"; }

# reach LABEL MODE URL [REF]: does git ls-remote reach URL without any prompt?
# MODE "anonymous" disables credential helpers; MODE "own" uses the user's git
# credential setup (helpers, ssh-agent). Credentials are never printed.
reach() {
  local label="$1" mode="$2" url="$3" ref="${4:-}"
  local out rc=0
  local -a cfg=()
  [[ "$mode" == anonymous ]] && cfg=(-c credential.helper=)
  out="$(GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=true SSH_ASKPASS=true \
    GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=20' \
    timeout "$T_SHORT" git ${cfg[@]+"${cfg[@]}"} ls-remote "$url" ${ref:+"$ref"} </dev/null 2>&1)" || rc=$?
  if [[ $rc -eq 0 && -n "$out" ]]; then
    kv "$label" "ok  $(printf '%s\n' "$out" | head -n 1)"
  elif [[ $rc -eq 0 ]]; then
    kv "$label" "reached, but ref '${ref}' not found"
  else
    kv "$label" "FAILED (exit $rc): $(printf '%s\n' "$out" | grep -v '^[[:space:]]*$' | head -n 2 | tr '\n' ' ' | strip_credentials)"
  fi
}

# reach_all NAME SLUG REF: anonymous https, https with own credentials, ssh.
reach_all() {
  local name="$1" slug="$2" ref="$3"
  reach "$name https anonymous" anonymous "https://github.com/$slug.git" "$ref"
  reach "$name https own credentials" own "https://github.com/$slug.git" "$ref"
  reach "$name ssh" own "git@github.com:$slug.git" "$ref"
}

# ---------------------------------------------------------------- sections
s_host_and_tools() {
  section "1 host and tools"
  kv "inventory version" "$INVENTORY_VERSION"
  kv "date (UTC)" "$(date -u '+%Y-%m-%d %H:%M:%S')"
  kv "host" "$(hostname -s 2>/dev/null || echo unknown)"
  # shellcheck disable=SC1091 # system file, read in a subshell
  kv "os" "$(. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}" || echo unknown)"
  kv "kernel, arch" "$(uname -sr) $(uname -m)"
  kv "cpus on this node" "$(nproc 2>/dev/null || echo unknown)"
  kv "script clone" "$SCRIPT_DIR"
  kv "script commit" "$(git_ro -C "$SCRIPT_DIR" log -1 --format='%h %cs' 2>/dev/null || echo unknown) on $(git_ro -C "$SCRIPT_DIR" symbolic-ref --short -q HEAD 2>/dev/null || echo detached)"
  kv "bash" "${BASH_VERSION}"
  kv "lmod" "${LMOD_VERSION:-not detected}"
  kv "loaded modules" "${LOADEDMODULES:-none}"
  kv "http(s)_proxy set" "$([[ -n "${http_proxy:-}${https_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}" ]] && echo yes || echo no)"
  local tool
  for tool in apptainer singularity sbatch srun git python3 shellcheck; do
    kv "which $tool" "$(command -v "$tool" 2>/dev/null || echo 'not on PATH')"
  done
  probe "apptainer version" apptainer --version
  probe "singularity version" singularity --version
  probe "slurm version" sinfo --version
  probe "git version" git --version
  probe "python3 version" python3 --version
  probe "python3 host packages (flexure_to check/export need numpy, scipy, yaml)" \
    python3 -c 'import importlib
for m in ("numpy", "scipy", "yaml"):
    try:
        print(m, getattr(importlib.import_module(m), "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)'
}

s_accounts() {
  section "2 accounts and shares"
  probe "my_share_info (Euler share command)" my_share_info
  probe "default account" sacctmgr -n -P show user "$EUSER" format=User,DefaultAccount
  printf '\n# columns: Cluster|Account|Partition|QOS|DefaultQOS|MaxJobs|MaxSubmit|MaxWall|GrpTRES|MaxTRES\n'
  probe "associations" sacctmgr -n -P show assoc where user="$EUSER" \
    format=Cluster,Account,Partition,QOS,DefaultQOS,MaxJobs,MaxSubmit,MaxWall,GrpTRES,MaxTRES
  probe "fair share" sshare -U
  printf '\n# columns: Name|Priority|MaxWall|MaxTRESPU|MaxJobsPU|MaxSubmitPU|MaxTRES\n'
  printf -- '--- QOS limits (first 40 lines)\n'
  if have sacctmgr; then
    timeout "$T_SHORT" sacctmgr -n -P show qos \
      format=Name,Priority,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU,MaxTRES </dev/null 2>&1 | limit 40 || true
  else
    echo "[not available: sacctmgr]"
  fi
}

s_slurm_limits() {
  section "3 Slurm limits"
  printf -- '--- scontrol show config (selected keys)\n'
  if have scontrol; then
    timeout "$T_SHORT" scontrol show config </dev/null 2>&1 |
      grep -E '^(ClusterName|SLURM_VERSION|MaxArraySize|MaxJobCount|MaxStepCount|MaxTasksPerNode|DefMemPerCPU|DefMemPerNode|MaxMemPerCPU|MaxMemPerNode|EnforcePartLimits|SchedulerType|SchedulerParameters|SelectType|SelectTypeParameters|PriorityType|PreemptMode|OverTimeLimit|KillWait|TmpFS|JobSubmitPlugins|AccountingStorageEnforce|MpiDefault|ProctrackType|TaskPlugin) ' ||
      echo "[no matching keys or scontrol failed]"
  else
    echo "[not available: scontrol]"
  fi
  printf '\n--- partitions (partition avail timelimit default-time cpus memory-MB nodes)\n'
  if have sinfo; then
    timeout "$T_SHORT" sinfo -h -o '%P %a %l %L %c %m %D' </dev/null 2>&1 | sort -u | limit 60 || true
    printf '\n--- node types (count cpus memory-MB features), most common first\n'
    timeout "$T_SHORT" sinfo -h -N -o '%c %m %f' </dev/null 2>&1 | sort | uniq -c | sort -rn | limit 25 || true
  else
    echo "[not available: sinfo]"
  fi
}

s_recent_jobs() {
  section "4 recent jobs (this user, last 120 days, allocation lines)"
  if ! have sacct; then
    echo "[not available: sacct]"
    return 0
  fi
  local since
  since="$(date -d '120 days ago' '+%Y-%m-%d' 2>/dev/null || echo now-120days)"
  printf '# columns: JobID|JobName|Partition|Account|AllocCPUS|ReqMem|Timelimit|Elapsed|TotalCPU|State|ExitCode|Start\n'
  timeout "$T_SHORT" sacct -X -n -P -u "$EUSER" -S "$since" \
    --format=JobID,JobName%40,Partition,Account,AllocCPUS,ReqMem,Timelimit,Elapsed,TotalCPU,State,ExitCode,Start \
    </dev/null 2>&1 | tail -n 60 || echo "[sacct failed]"
}

s_storage() {
  section "5 storage"
  kv "HOME" "$HOME"
  kv "SCRATCH" "$SCRATCH"
  kv "TMPDIR (login node)" "${TMPDIR:-unset}"
  probe "lquota (Euler quota command)" lquota
  probe "df home and scratch" df -hP "$HOME" "$SCRATCH"
  printf '\n--- permanent project storage visible to this user\n'
  local base dir
  for base in /cluster/project /cluster/work; do
    kv "$base exists" "$([[ -d "$base" ]] && echo yes || echo no)"
  done
  if [[ ${#STORE_DIRS[@]} -eq 0 ]]; then
    echo "no project or work directory found for this user's groups, and none writable"
  fi
  for dir in ${STORE_DIRS[@]+"${STORE_DIRS[@]}"}; do
    printf '%s  readable=%s writable=%s\n' "$dir" \
      "$([[ -r "$dir" ]] && echo yes || echo no)" "$([[ -w "$dir" ]] && echo yes || echo no)"
    timeout "$T_SHORT" df -hP "$dir" 2>&1 | tail -n 1 || true
  done
  printf '\n--- top level of HOME (non-hidden entries)\n'
  timeout "$T_SHORT" ls -l --time-style=+%F "$HOME" 2>&1 | limit 50 || true
  printf '\n--- top level of SCRATCH (non-hidden entries)\n'
  timeout "$T_SHORT" ls -l --time-style=+%F "$SCRATCH" 2>&1 | limit 50 || true
}

s_images() {
  section "6 container images"
  printf '# columns: modified | size GiB | path [-> link target]\n'
  local root
  local -a sifs=()
  for root in "${ROOTS[@]}"; do
    while IFS= read -r f; do
      sifs+=("$f")
    done < <(find_in "$root" "$DEPTH" -name '*.sif')
  done
  if [[ ${#sifs[@]} -eq 0 ]]; then
    echo "no *.sif file found within depth $DEPTH of the search roots"
  else
    mapfile -t sifs < <(printf '%s\n' "${sifs[@]}" | sort -u)
    local f
    for f in "${sifs[@]}"; do
      find "$f" -maxdepth 0 -printf '%TY-%Tm-%Td %TH:%TM | %s | %p | %l\n' 2>/dev/null |
        awk -F' [|] ' '{ link = ($4 != "") ? " -> " $4 : ""; printf "%s | %.2f | %s%s\n", $1, $2 / 1073741824, $3, link }' ||
        true
    done
    if have apptainer; then
      local n=0
      for f in "${sifs[@]}"; do
        n=$((n + 1))
        [[ $n -le 10 ]] || break
        printf '\n--- labels of %s\n' "$f"
        timeout "$T_SHORT" apptainer inspect --labels "$f" </dev/null 2>&1 | limit 20 || true
      done
    fi
  fi
  printf '\n--- apptainer cache (default location)\n'
  if have apptainer; then
    timeout "$T_SHORT" apptainer cache list </dev/null 2>&1 | limit 10 || true
    # EngiBench's runner sets APPTAINER_CACHEDIR=$SCRATCH/.apptainer
    if [[ -d "$SCRATCH/.apptainer" ]]; then
      printf '\n--- apptainer cache used by EngiBench (%s)\n' "\$SCRATCH/.apptainer"
      APPTAINER_CACHEDIR="$SCRATCH/.apptainer" timeout "$T_SHORT" apptainer cache list </dev/null 2>&1 | limit 10 || true
    fi
  else
    echo "[not available: apptainer]"
  fi
}

declare -a CLONES=()
s_clones() {
  section "7 clones"
  local root gitpath
  local -a repos=()
  for root in "${ROOTS[@]}"; do
    while IFS= read -r gitpath; do
      repos+=("$(dirname "$gitpath")")
    done < <(timeout "$T_FIND" find "$root" -maxdepth "$((DEPTH + 1))" \
      \( -name node_modules -o -name .cache -o -name .local -o -name .conda -o -name venv \
      -o -name .venv -o -name site-packages -o -name .apptainer -o -name .singularity \) -prune -o \
      -name .git -print -prune 2>/dev/null || true)
  done
  if [[ ${#repos[@]} -eq 0 ]]; then
    echo "no git repository found within depth $DEPTH of the search roots"
    return 0
  fi
  mapfile -t repos < <(printf '%s\n' "${repos[@]}" | sort -u)
  local repo origin name ident others remotes
  others=""
  for repo in "${repos[@]}"; do
    origin="$(git_ro -C "$repo" remote get-url origin 2>/dev/null | strip_credentials || true)"
    name="$(basename "$repo")"
    ident="$(printf '%s %s\n' "$name" "$origin")"
    if ! grep -qiE "$CLONE_NAME_RE" <<<"$ident"; then
      others+="  $repo  (origin: ${origin:-none})"$'\n'
      continue
    fi
    CLONES+=("$repo")
    printf '\n--- %s\n' "$repo"
    kv "origin" "${origin:-none}"
    remotes="$(git_ro -C "$repo" remote 2>/dev/null | grep -vx origin | while read -r r; do
      printf '%s=%s ' "$r" "$(git_ro -C "$repo" remote get-url "$r" 2>/dev/null | strip_credentials)"
    done || true)"
    kv "other remotes" "${remotes:-none}"
    kv "branch" "$(git_ro -C "$repo" symbolic-ref --short -q HEAD 2>/dev/null || echo '(detached HEAD)')"
    kv "upstream of branch" "$(git_ro -C "$repo" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || echo none)"
    kv "head commit" "$(git_ro -C "$repo" log -1 --format='%h %cs %s' 2>/dev/null | cut -c1-100 || echo unknown)"
    kv "describe" "$(git_ro -C "$repo" describe --tags --always 2>/dev/null || echo unknown)"
    kv "changed or untracked paths" "$(git_ro -C "$repo" status --porcelain 2>/dev/null | wc -l)"
    if grep -qi 'engibench' <<<"$ident"; then
      kv "has branch $FORK_BRANCH" "$(git_ro -C "$repo" rev-parse --verify -q "refs/heads/$FORK_BRANCH" >/dev/null 2>&1 && echo yes || echo no)"
    fi
    if grep -qiE 'to_fixtures|flexure_to' <<<"$ident"; then
      kv "has tag $TO_FIXTURES_TAG" "$(git_ro -C "$repo" rev-parse --verify -q "refs/tags/$TO_FIXTURES_TAG" >/dev/null 2>&1 && echo yes || echo no)"
    fi
  done
  printf '\n--- other git repositories (path and origin only)\n'
  if [[ -n "$others" ]]; then
    printf '%s' "$others"
  else
    echo "  none"
  fi
}

s_batch_scripts() {
  section "8 batch scripts (by name only)"
  printf '# columns: modified | path | tracked in its repository?\n'
  local -a dirs=() found=()
  local repo
  for repo in ${CLONES[@]+"${CLONES[@]}"}; do
    dirs+=("$(dirname "$repo")")
  done
  local d f
  for d in ${dirs[@]+"${dirs[@]}"}; do
    while IFS= read -r f; do found+=("$f"); done < <(find_in "$d" 4 \( -name '*.sbatch' -o -name '*.slurm' \))
  done
  for d in "$HOME" "$SCRATCH"; do
    while IFS= read -r f; do found+=("$f"); done < <(find_in "$d" 2 \( -name '*.sbatch' -o -name '*.slurm' \))
  done
  if [[ ${#found[@]} -eq 0 ]]; then
    echo "no *.sbatch or *.slurm file found"
    return 0
  fi
  mapfile -t found < <(printf '%s\n' "${found[@]}" | sort -u)
  local top tracked
  for f in "${found[@]}"; do
    tracked="no repository"
    if top="$(git_ro -C "$(dirname "$f")" rev-parse --show-toplevel 2>/dev/null)"; then
      if git_ro -C "$top" ls-files --error-unmatch -- "$f" >/dev/null 2>&1; then
        tracked="tracked in $(basename "$top")"
      else
        tracked="untracked in $(basename "$top")"
      fi
    fi
    printf '%s | %s | %s\n' "$(date -r "$f" '+%Y-%m-%d %H:%M' 2>/dev/null || echo '?')" "$f" "$tracked"
  done | limit 80 || true
}

s_git_reach() {
  section "9 git reachability from this node"
  printf '# "ok" prints the ref found; ssh needs a loaded key (ssh-agent) or a key without passphrase\n'
  kv "fork (from this clone's origin)" "${FORK_SLUG:-not found}"
  if [[ -n "$FORK_SLUG" ]]; then
    reach_all "fork $FORK_BRANCH" "$FORK_SLUG" "refs/heads/$FORK_BRANCH"
  else
    echo "fork URL unknown: run the script from a clone of the fork, or set FLEXURE_FORK_URL"
  fi
  reach_all "TO_fixtures $TO_FIXTURES_TAG" "$TO_FIXTURES_SLUG" "refs/tags/$TO_FIXTURES_TAG"
  reach_all "EngiOpt HEAD" "$ENGIOPT_SLUG" HEAD
}

main() {
  printf 'flexure3d Euler inventory (task T00). User name replaced by <euler-user>.\n'
  s_host_and_tools
  s_accounts
  s_slurm_limits
  s_recent_jobs
  s_storage
  s_images
  s_clones
  s_batch_scripts
  s_git_reach
  printf '\n===== end of inventory =====\n'
}

# ---------------------------------------------------------------- run
# Escape the user name for sed, then replace it everywhere in the report.
escape_sed() { printf '%s' "$1" | sed 's/[][\.*^$/&]/\\&/g'; }
sed_args=(-e "s/$(escape_sed "$EUSER")/<euler-user>/g")
if [[ -n "${USER:-}" && "$USER" != "$EUSER" ]]; then
  sed_args+=(-e "s/$(escape_sed "$USER")/<euler-user>/g")
fi

progress "writing $OUT (takes a few minutes)"
tmp_out="$OUT.partial"
main 2>&1 | sed "${sed_args[@]}" >"$tmp_out"
mv -f "$tmp_out" "$OUT"
progress "done: $OUT ($(wc -l <"$OUT") lines)"
progress "copy this file to docs/inbox/T00/ on your own machine"
