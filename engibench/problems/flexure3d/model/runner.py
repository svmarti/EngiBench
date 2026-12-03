"""Solve a given density with flexure_to in the Firedrake container.

`FlexureRunner.solve` writes a folder that `flexure_to evaluate` can read:

    run.yaml       the settings of the solve (`settings.py`)
    w0_grid.json   the strain energies of the solid cube, which alpha refers to
    design.npz     the density, under the name rho_grid

and starts `evaluate` under the container's mpiexec. It solves two fields: the density as
it is, which is the result, and the thresholded one. The threshold is set to 0, which
turns the second field into the solid cube. That is the cheapest field to solve, and its
energies show whether the reference energies belong to this setup.

The compiled kernels of Firedrake go to a writable folder that is mounted into the
container; without it, Apptainer's small in-memory disk fills up and the solve fails or
hangs. flexure_to's wrapper script gives every MPI rank its own cache in there. The
folder lives as long as the runner, so only the first solve has to compile.

All ranks must find the same kernels: compiling is a collective step that only the ranks
without the kernel take part in, so a solve in which some ranks have it and others do not
waits forever. Every number of ranks therefore has its own folder, and a solve that did
not end properly, which may have stopped the ranks at different points, gets its folder
removed.

flexure_to's exit code is not a reliable verdict, so a solve is judged by its report. Every
solve has a time limit, because an MPI program can hang instead of ending.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import tempfile
import threading
from typing import Any, TYPE_CHECKING

import numpy as np

from engibench.problems.flexure3d.model.settings import load
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import run_file
from engibench.problems.flexure3d.model.settings import simulation_settings
from engibench.problems.flexure3d.model.source import source_dir
from engibench.problems.flexure3d.model.source import version
from engibench.utils import container

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy.typing as npt

SOURCE = "/flexure/src"
WORK = "/flexure/work"
CACHE = "/flexure/cache"
"""The mount points in the container."""

CONTAINER_ENVIRONMENT = {
    "PYTHONPATH": SOURCE,
    "PYTHONDONTWRITEBYTECODE": "1",
    "HOME": f"{CACHE}/home",
    "TMPDIR": f"{CACHE}/tempdir",
    "XDG_CACHE_HOME": f"{CACHE}/xdg",
    "PYOP2_CACHE_DIR": f"{CACHE}/pyop2",
    "FIREDRAKE_TSFC_KERNEL_CACHE_DIR": f"{CACHE}/tsfc",
}

SHIPPED_ENERGIES = Path(__file__).parent / "reference_energies.json"
"""Reference energies of the solid cube, from the runs that generated the dataset."""

SOLVE_STARTED = "[eval] field continuum"
"""flexure_to prints this when it has read everything and starts to solve the design."""

_KILL_AFTER_S = 30
_CONTAINER_START_S = 300.0
"""Time for starting the container, added to the limit of the solve."""
_REFERENCE_RTOL = 1e-3
_LOG_LINES = 30


class SolverRunError(RuntimeError):
    """The solver could not be used at all. The design is not the reason."""


@dataclass(frozen=True)
class Solve:
    """The response of one density to the six motions."""

    alpha: dict[str, float]
    """Strain energy over that of the solid cube; NaN where the solve failed."""

    stiffness: dict[str, float]
    """2 W / load^2, in N/mm for translations and N mm/rad for rotations; NaN where the solve failed."""

    energy: dict[str, float]
    """Strain energy W in N mm; NaN where the solve failed."""

    failure: str
    """Why a motion has no result; empty if all six have one."""

    @property
    def complete(self) -> bool:
        """Whether all six motions have a result."""
        return not self.failure


def failed_solve(reason: str) -> Solve:
    """A solve without any result."""
    nothing = dict.fromkeys(MOTIONS, math.nan)
    return Solve(nothing, dict(nothing), dict(nothing), reason)


def default_cache_dir() -> Path:
    """Where solved reference energies are kept."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "engibench" / "flexure3d"


class FlexureRunner:
    """Solves densities in the container. One solve at a time; use one runner per process."""

    def __init__(
        self,
        image: str,
        *,
        timeout: float = 1800.0,
        energies_dir: Path | str | None = None,
        work_dir: Path | str | None = None,
        keep_files: bool = False,
        execute: Callable[[Path, list[str]], None] | None = None,
    ) -> None:
        """Configure the solver.

        Args:
            image: Container image with Firedrake.
            timeout: Limit of one solve in seconds, without the start of the container.
            energies_dir: Folder for solved reference energies (default: `default_cache_dir`).
            work_dir: Parent of the temporary folders (default: the system's).
            keep_files: Keep the folder of every solve; `last_folder` names the latest one.
            execute: Replacement for the container, called with the working folder and the
                command. For tests.
        """
        if timeout <= 0.0:
            raise ValueError("timeout must be positive")
        self.image = image
        self.timeout = timeout
        self.energies_dir = Path(energies_dir) if energies_dir is not None else default_cache_dir()
        self.work_dir = None if work_dir is None else str(work_dir)
        self.keep_files = keep_files
        self.last_folder: Path | None = None
        self.energies_source = ""
        """Where the latest reference energies came from: "package", "cache" or "solved"."""
        self._execute = execute
        self._kernels: dict[int, tempfile.TemporaryDirectory[str]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ solves
    def solve(self, density: npt.NDArray[Any], *, binary: bool, ranks: int) -> Solve:
        """Solve a density of shape (n, n, n), axis order z, y, x.

        `binary` says that it holds only 0 and 1, which needs other solver tolerances.
        """
        reference = self.reference_energies(density.shape[0], ranks)
        result, solid = self._evaluate(density, reference, binary=binary, ranks=ranks)
        for motion, energy in solid.items():
            if not abs(energy / reference[motion] - 1.0) <= _REFERENCE_RTOL:
                raise SolverRunError(
                    f"The solid cube has the strain energy {energy} in {motion}, but the reference energies say "
                    f"{reference[motion]}. They belong to another setup; remove {self.energies_dir} and try again."
                )
        return result

    def reference_energies(self, n: int, ranks: int) -> dict[str, float]:
        """The strain energies of the solid cube: shipped, from the cache folder, or solved now."""
        wanted = {"flexure_to": version(), "settings": simulation_settings(n, binary=False)}
        for entry in json.loads(SHIPPED_ENERGIES.read_text(encoding="utf-8")):
            if {key: entry[key] for key in wanted} == wanted:
                self.energies_source = "package"
                return dict(entry["energies"])
        key = hashlib.sha256(json.dumps(wanted, sort_keys=True).encode()).hexdigest()[:16]
        path = self.energies_dir / f"solid-cube-n{n}-{key}.json"
        if path.is_file():
            self.energies_source = "cache"
            return dict(json.loads(path.read_text(encoding="utf-8"))["energies"])
        result, _ = self._evaluate(np.ones((n, n, n)), dict.fromkeys(MOTIONS, 1.0), binary=False, ranks=ranks)
        if not result.complete:
            raise SolverRunError(f"The solid cube with n = {n} could not be solved: {result.failure}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps({**wanted, "energies": result.energy}, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        self.energies_source = "solved"
        return result.energy

    def _evaluate(
        self, density: npt.NDArray[Any], reference: Mapping[str, float], *, binary: bool, ranks: int
    ) -> tuple[Solve, dict[str, float]]:
        """Run `flexure_to evaluate`: the response of the density, and the energies of the solid cube."""
        folder = Path(tempfile.mkdtemp(prefix="engibench-flexure3d-", dir=self.work_dir)).resolve()
        self.last_folder = folder
        keep = self.keep_files
        try:
            write_inputs(folder, density, reference, binary=binary)
            ended = self._launch(folder, ranks)
            report = folder / "evaluation.json"
            if report.is_file():
                fields = json.loads(report.read_text(encoding="utf-8"))["fields"]
                solid = {m: w for m, w in fields["raw"]["W"].items() if w is not None}
                return _read_field(fields["continuum"]), solid
            self._forget_kernels(ranks)
            log = _log_tail(folder / "run.log")
            if ended == "timeout":
                return failed_solve(f"not solved within {self.timeout:g} s"), {}
            if SOLVE_STARTED in log.full:
                return failed_solve(f"the solver ended without a result: {log.last_line}"), {}
            keep = True
            raise SolverRunError(f"flexure_to did not start: {ended}\nFiles: {folder}\nEnd of its output:\n{log.tail}")
        finally:
            if not keep:
                shutil.rmtree(folder, ignore_errors=True)

    # ------------------------------------------------------------ the container
    def _launch(self, folder: Path, ranks: int) -> str:
        """Run the solver. Returns how it ended: "" for exit code 0, "timeout", or the error."""
        argv = command(ranks, self.timeout)
        with self._lock:
            try:
                if self._execute is None:
                    self._run_container(folder, argv, self._kernel_folder(ranks))
                else:
                    self._execute(folder, argv)
            except TimeoutError:
                return "timeout"
            except RuntimeError as error:
                # `timeout` ends with 124, or with 137 if it had to kill the solver.
                text = str(error)
                return "timeout" if any(f"exit code {code}:" in text for code in (124, 137)) else text
        return ""

    def _kernel_folder(self, ranks: int) -> Path:
        """The folder with the kernels that solves with this number of ranks have compiled."""
        if ranks not in self._kernels:
            self._kernels[ranks] = tempfile.TemporaryDirectory(
                prefix="engibench-flexure3d-cache-", dir=self.work_dir, ignore_cleanup_errors=True
            )
        folder = Path(self._kernels[ranks].name).resolve()
        for target in CONTAINER_ENVIRONMENT.values():
            if target.startswith(CACHE):
                (folder / target.removeprefix(CACHE + "/")).mkdir(exist_ok=True)
        return folder

    def _forget_kernels(self, ranks: int) -> None:
        """Let the next solve with this number of ranks compile again."""
        kernels = self._kernels.pop(ranks, None)
        if kernels is not None:
            kernels.cleanup()

    def _run_container(self, folder: Path, argv: list[str], kernels: Path) -> None:
        container.run(
            argv,
            self.image,
            mounts=((str(source_dir()), SOURCE), (str(folder), WORK), (str(kernels), CACHE)),
            env=CONTAINER_ENVIRONMENT,
            sync_uid=True,
            timeout=self.timeout + _KILL_AFTER_S + _CONTAINER_START_S,
        )


def command(ranks: int, timeout: float) -> list[str]:
    """The command line inside the container. Its output goes to run.log in the working folder.

    Every solve goes through mpiexec, also with one rank, and has its own time limit.
    """
    solver = [
        *("timeout", f"--kill-after={_KILL_AFTER_S}", f"{timeout:g}"),
        *("mpiexec", "-n", str(ranks), "bash", f"{SOURCE}/flexure_to/mpi_rank_cache.sh"),
        *("python3", "-m", "flexure_to.cli", "evaluate", "--run", WORK, "--from", f"{WORK}/design.npz"),
        *("--geometry", "raw", "--cutoff", "0", "--out", f"{WORK}/evaluation.json"),
    ]
    return ["bash", "-c", f"exec {shlex.join(solver)} >{WORK}/run.log 2>&1"]


def write_inputs(folder: Path, density: npt.NDArray[Any], reference: Mapping[str, float], *, binary: bool) -> None:
    """Write the files that `flexure_to evaluate` reads."""
    settings = simulation_settings(density.shape[0], binary=binary)
    (folder / "run.yaml").write_text(run_file(settings, "Written by EngiBench's Flexure3D."), encoding="utf-8")
    grid = {"motions": {m: {"loads": [load(m)], "W0": [reference[m]]} for m in MOTIONS}}
    (folder / "w0_grid.json").write_text(json.dumps(grid), encoding="utf-8")
    np.savez_compressed(folder / "design.npz", rho_grid=np.asarray(density, dtype=np.float64))


def _number(value: Any) -> float:
    return math.nan if value is None else float(value)


def _read_field(field: Mapping[str, Any]) -> Solve:
    failures = {m: f["message"] for m, f in (field.get("failures") or {}).items()}
    for motion in MOTIONS:
        if not math.isfinite(_number(field["alpha"].get(motion))):
            failures.setdefault(motion, "no result")
    return Solve(
        alpha={m: _number(field["alpha"].get(m)) for m in MOTIONS},
        stiffness={m: _number(field["K"].get(m)) for m in MOTIONS},
        energy={m: _number(field["W"].get(m)) for m in MOTIONS},
        failure="; ".join(f"{m}: {' '.join(text.split())}" for m, text in failures.items()),
    )


@dataclass(frozen=True)
class _Log:
    full: str
    tail: str
    last_line: str


def _log_tail(path: Path) -> _Log:
    full = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    lines = [line for line in full.splitlines() if line.strip()]
    return _Log(full, "\n".join(lines[-_LOG_LINES:]), lines[-1] if lines else "no output")
