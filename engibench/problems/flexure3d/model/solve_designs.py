"""Solve a list of densities with flexure_to. This script runs inside the container.

    mpiexec -n RANKS bash .../mpi_rank_cache.sh python3 solve_designs.py FOLDER

`runner.py` copies it into FOLDER and starts it. FOLDER also holds

    density.yaml, binary.yaml   the settings for densities and for fields of 0 and 1
    designs.npz                 `designs`, an array of shape (number, n, n, n)
    task.json                   `binary`: which settings each design needs
                                `limits`: the time limit of each design in seconds
                                `setup_limit`: the one of everything before the first solve

and the script writes result-0000.json, result-0001.json, ... with the strain energies of
the six motions. Each appears when its design is solved, so what is there can be used even
if the script does not reach the end.

The mesh is built once. Every design gets solvers of its own, as in a process of its own:
the preconditioner keeps the coarse grids of the first matrix it sees (PETSc's default),
so with shared solvers a result would depend on the designs before it.

flexure_to's density filter is left out. A solve of a given density does not use it, and
building it for n = 32 takes longer than solving a design.

An MPI program can hang instead of ending. Every rank therefore has a timer that ends it
when its limit is over, whatever it is waiting for, and `mpiexec` then ends the others.
"""

from __future__ import annotations

import faulthandler
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

STARTED = "[solve] design"
"""Printed before the solves of a design, with its number."""

TIMED_OUT = "Timeout ("
"""What Python's fault handler prints when it ends a process."""

NO_FILTER = 0.5
"""A filter radius in elements that reaches no other element."""

EXIT_LIMIT_S = 60.0
"""For ending the MPI processes when all results are written."""


def limit(seconds: float) -> None:
    """End this process if it is not told otherwise within this time."""
    faulthandler.dump_traceback_later(seconds, exit=True)


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write a file that is complete as soon as it exists."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temporary, path)


def main(folder: Path) -> None:
    """Solve the designs in `folder`; see the module text."""
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    limit(task["setup_limit"])

    # The limit also covers these imports, which start MPI.
    from firedrake.petsc import garbage_cleanup  # noqa: PLC0415
    from flexure_to import evaluate  # noqa: PLC0415
    from flexure_to import params  # noqa: PLC0415
    from flexure_to import solver  # noqa: PLC0415
    from flexure_to.loop import peak_rss_gb  # noqa: PLC0415
    from flexure_to.model import Model  # noqa: PLC0415
    from mpi4py import MPI  # noqa: PLC0415

    is_root = MPI.COMM_WORLD.rank == 0

    def say(text: str) -> None:
        if is_root:
            print(text, flush=True)

    with np.load(folder / "designs.npz", allow_pickle=False) as data:
        designs = data["designs"]
    configs = {}
    for name in ("density", "binary"):
        config, _ = params.resolve(str(folder / f"{name}.yaml"))
        configs[name] = config.with_overrides(filter_radius=NO_FILTER)

    model = None
    for k, (design, binary, seconds) in enumerate(zip(designs, task["binary"], task["limits"], strict=True)):
        start = time.time()
        config = configs["binary" if binary else "density"]
        if model is None:
            model = Model(config)
        else:
            model.config, model.motions = config, solver.build_motions(config, model)
        say(f"{STARTED} {k}: {'0 and 1' if binary else 'density'}, limit {seconds:g} s")
        limit(seconds)
        # With reference energies of 1, flexure_to's alphas are the energies themselves.
        entry = evaluate.evaluate_field(model, design, label=f"design {k}", W0=dict.fromkeys(evaluate.MOTIONS, 1.0))
        if is_root:
            write_json(folder / f"result-{k:04d}.json", {"W": entry["W"], "failures": entry["failures"]})
        limit(task["setup_limit"])
        # Free the matrices of this design before the next ones are made.
        model.motions = {}
        garbage_cleanup(model.mesh)
        memory = peak_rss_gb()  # a collective call
        say(f"[solve] design {k} done in {time.time() - start:.1f} s; largest memory of a rank so far {memory:.2f} GB")
    limit(EXIT_LIMIT_S)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
