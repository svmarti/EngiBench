#!/bin/bash
# Per-rank Firedrake/pytools/loopy caches : at R>=8 the ranks race on
# one shared loopy sqlite cache and deadlock. One XDG/PYOP2/TSFC cache per rank
# removes it. Invoked by the generated run_to.sbatch as:
#   mpiexec -n R bash flexure_to/mpi_rank_cache.sh python3 -m flexure_to.cli ...
#
# TMPDIR must be a node-local, per-job directory: the run_to.sbatch template
# points it at the scheduler's node-local scratch (off the shared parallel
# filesystem, whose inode quota four concurrent runs exhausted), so these
# per-rank subdirs never land on the shared filesystem. Do not point TMPDIR at
# a dir shared by concurrent jobs — the subdirs are keyed by rank only.
R="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}"
B="${TMPDIR:-/tmp}"
export XDG_CACHE_HOME="$B/xdg_rank_$R"
export PYOP2_CACHE_DIR="$B/pyop2_rank_$R"
export FIREDRAKE_TSFC_KERNEL_CACHE_DIR="$B/tsfc_rank_$R"
mkdir -p "$XDG_CACHE_HOME" "$PYOP2_CACHE_DIR" "$FIREDRAKE_TSFC_KERNEL_CACHE_DIR"
exec "$@"
