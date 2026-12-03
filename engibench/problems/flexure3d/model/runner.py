"""Run flexure_to in the Firedrake container.

`FlexureRunner.solve` computes the response of a list of densities. It writes them into a
folder and starts `solve_designs.py` under the container's mpiexec, which solves one after
the other. The first call also solves the solid cube. Its strain energies are what alpha
refers to; where they are known already, they show whether the known ones belong to this
setup.

`FlexureRunner.optimize` runs an optimisation with flexure_to's own command line.

Both are judged by the files they leave, because flexure_to's exit code is not a reliable
verdict, and both have time limits, because an MPI program can hang instead of ending. What
they computed before a limit or a crash is used. A design that ends the solver is marked,
and the designs after it are solved in a new container.

The compiled kernels of Firedrake go to a writable folder that is mounted into the
container; without it, Apptainer's small in-memory disk fills up and the solve fails or
hangs. flexure_to's wrapper script gives every MPI rank its own cache in there. The
folder lives as long as the runner, so only the first solve has to compile.

All ranks must find the same kernels: compiling is a collective step that only the ranks
without the kernel take part in, so a solve in which some ranks have it and others do not
waits forever. Every number of ranks therefore has its own folder, and a run that did
not end properly, which may have stopped the ranks at different points, gets its folder
removed.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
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
import zipfile

import numpy as np

from engibench.problems.flexure3d.model import solve_designs
from engibench.problems.flexure3d.model.settings import load
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import run_file
from engibench.problems.flexure3d.model.settings import simulation_settings
from engibench.problems.flexure3d.model.source import source_dir
from engibench.problems.flexure3d.model.source import version
from engibench.utils import container

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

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

SETUP_LIMIT_S = 900.0
"""Time limit of everything before the first design: start, mesh, compiling, the solid cube."""

OPTIMIZATION_STARTED = "[to] W0 (mJ)"
"""flexure_to prints this when it is about to start the first cycle."""

_SCRIPT = Path(solve_designs.__file__)
_COMMENT = "Written by EngiBench's Flexure3D."
_KILL_AFTER_S = 30
_CONTAINER_START_S = 300.0
"""Time for starting the container, added to the limit of the program inside."""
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


@dataclass(frozen=True)
class Optimization:
    """What an optimisation reached."""

    density: npt.NDArray[np.float64] | None
    """The density of the last recorded cycle, shape (n, n, n). None if there is no cycle."""

    cycles: list[dict[str, float]]
    """The six alphas of every recorded cycle."""

    failure: str
    """Why it ended before its last cycle; empty if it did all cycles or converged."""


@dataclass(frozen=True)
class _Energies:
    """The strain energies of one field, NaN where the solve failed, and why it did."""

    values: dict[str, float]
    failure: str = ""


@dataclass(frozen=True)
class _End:
    """How a program in the container ended."""

    timed_out: bool
    error: str
    """Empty if the exit code was 0."""
    log: list[str]
    """The lines of its output that are not empty."""

    def printed(self, text: str) -> bool:
        return any(text in line for line in self.log)

    @property
    def last_line(self) -> str:
        return self.log[-1] if self.log else "no output"


def failed_solve(reason: str) -> Solve:
    """A solve without any result."""
    nothing = dict.fromkeys(MOTIONS, math.nan)
    return Solve(nothing, dict(nothing), dict(nothing), reason)


def default_cache_dir() -> Path:
    """Where solved reference energies are kept."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "engibench" / "flexure3d"


class FlexureRunner:
    """Runs flexure_to in the container. One call at a time; use one runner per process."""

    def __init__(
        self,
        image: str,
        *,
        timeout: float = 1800.0,
        optimization_timeout: float = 12 * 3600.0,
        energies_dir: Path | str | None = None,
        work_dir: Path | str | None = None,
        keep_files: bool = False,
        execute: Callable[[Path, list[str]], None] | None = None,
    ) -> None:
        """Configure the solver.

        Args:
            image: Container image with Firedrake.
            timeout: Limit for solving one design in seconds.
            optimization_timeout: Limit of one optimisation in seconds.
            energies_dir: Folder for solved reference energies (default: `default_cache_dir`).
            work_dir: Parent of the temporary folders (default: the system's).
            keep_files: Keep the folder of every call; `last_folder` names the latest one.
            execute: Replacement for the container, called with the working folder and the
                command. For tests.
        """
        if timeout <= 0.0 or optimization_timeout <= 0.0:
            raise ValueError("the time limits must be positive")
        self.image = image
        self.timeout = timeout
        self.optimization_timeout = optimization_timeout
        self.energies_dir = Path(energies_dir) if energies_dir is not None else default_cache_dir()
        self.work_dir = None if work_dir is None else str(work_dir)
        self.keep_files = keep_files
        self.last_folder: Path | None = None
        self.energies_source = ""
        """Where the latest reference energies came from: "package", "cache" or "solved"."""
        self._execute = execute
        self._checked: set[int] = set()
        """The meshes whose reference energies this runner has compared with a solve."""
        self._kernels: dict[int, tempfile.TemporaryDirectory[str]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ solving designs
    def solve(self, densities: Sequence[npt.NDArray[Any]], *, ranks: int) -> list[Solve]:
        """Solve densities of the same shape (n, n, n), axis order z, y, x.

        Fields that hold only 0 and 1 are solved with other solver tolerances.
        """
        if not densities:
            return []
        n = densities[0].shape[0]
        reference = self._known_energies(n)
        if reference is None or n not in self._checked:
            solid, *solved = self._solve_fields([np.ones((n, n, n)), *densities], ranks, solid_first=True)
            if reference is None:
                reference = solid.values
                self._store_energies(n, reference)
            self._compare(solid.values, reference)
            self._checked.add(n)
        else:
            solved = self._solve_fields(densities, ranks)
        return [
            Solve(
                alpha={m: w / reference[m] for m, w in energies.values.items()},
                stiffness={m: 2.0 * w / load(m) ** 2 for m, w in energies.values.items()},
                energy=energies.values,
                failure=energies.failure,
            )
            for energies in solved
        ]

    def _solve_fields(
        self, fields: Sequence[npt.NDArray[Any]], ranks: int, *, solid_first: bool = False
    ) -> list[_Energies]:
        """The strain energies of the fields, from as many containers as it takes."""
        out: list[_Energies] = []
        while len(out) < len(fields):
            solved, end = self._start_solves(fields[len(out) :], ranks, solid_first=solid_first and not out)
            out += solved
            if len(out) < len(fields) and (end.timed_out or not solved):
                reason = (
                    f"not solved within {self.timeout:g} s"
                    if end.timed_out
                    else f"the solver ended without a result: {end.last_line}"
                )
                out.append(_Energies(dict.fromkeys(MOTIONS, math.nan), reason))
            # Otherwise the solver crashed after other designs. The reason can be what they
            # left, for example in memory, so the design gets a solver that starts with it.
        return out

    def _start_solves(
        self, fields: Sequence[npt.NDArray[Any]], ranks: int, *, solid_first: bool
    ) -> tuple[list[_Energies], _End]:
        """Solve the fields in one container: the results up to the first field without one, and how it ended."""
        limits = [self.timeout] * len(fields)
        if solid_first:
            limits[0] = SETUP_LIMIT_S
        with self._folder() as folder:
            write_designs(folder, fields, limits)
            # The script checks its limits itself. This one is for an mpiexec that does not end.
            end = self._launch(folder, ["python3", f"{WORK}/{_SCRIPT.name}", WORK], ranks, 2 * SETUP_LIMIT_S + sum(limits))
            solved: list[_Energies] = []
            while (path := folder / f"result-{len(solved):04d}.json").is_file():
                solved.append(_read_energies(json.loads(path.read_text(encoding="utf-8"))))
            if len(solved) < len(fields):
                self._forget_kernels(ranks)
            if solid_first and solved and solved[0].failure:
                raise SolverRunError(f"The solid cube could not be solved: {solved[0].failure}\nFiles: {folder}")
            if len(solved) < int(solid_first) or not (solved or end.printed(solve_designs.STARTED)):
                raise self._unusable(end)
            return solved, end

    # ------------------------------------------------------------ the reference energies
    def _wanted_energies(self, n: int) -> dict[str, Any]:
        return {"flexure_to": version(), "settings": simulation_settings(n, binary=False)}

    def _energies_file(self, n: int) -> Path:
        key = hashlib.sha256(json.dumps(self._wanted_energies(n), sort_keys=True).encode()).hexdigest()[:16]
        return self.energies_dir / f"solid-cube-n{n}-{key}.json"

    def _known_energies(self, n: int) -> dict[str, float] | None:
        """The strain energies of the solid cube: shipped or from the cache folder, else None."""
        wanted = self._wanted_energies(n)
        for entry in json.loads(SHIPPED_ENERGIES.read_text(encoding="utf-8")):
            if {key: entry[key] for key in wanted} == wanted:
                self.energies_source = "package"
                return dict(entry["energies"])
        path = self._energies_file(n)
        if path.is_file():
            self.energies_source = "cache"
            return dict(json.loads(path.read_text(encoding="utf-8"))["energies"])
        return None

    def _store_energies(self, n: int, energies: Mapping[str, float]) -> None:
        path = self._energies_file(n)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        content = {**self._wanted_energies(n), "energies": dict(energies)}
        temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        self.energies_source = "solved"

    def _compare(self, solved: Mapping[str, float], reference: Mapping[str, float]) -> None:
        for motion, energy in solved.items():
            if not abs(energy / reference[motion] - 1.0) <= _REFERENCE_RTOL:
                raise SolverRunError(
                    f"The solid cube has the strain energy {energy} in {motion}, but the reference energies say "
                    f"{reference[motion]}. They belong to another setup; remove {self.energies_dir} and try again."
                )

    # ------------------------------------------------------------ optimising
    def optimize(self, settings: Mapping[str, Any], *, ranks: int, start: npt.NDArray[Any] | None = None) -> Optimization:
        """Run an optimisation, from the density `start` if one is given."""
        with self._folder() as folder:
            (folder / "run.yaml").write_text(run_file(settings, _COMMENT), encoding="utf-8", newline="\n")
            program = ["python3", "-m", "flexure_to.cli", "run", f"{WORK}/run.yaml", "--out", f"{WORK}/run"]
            if start is not None:
                np.savez_compressed(folder / "start.npz", x_grid=np.asarray(start, dtype=np.float64))
                program += ["--init-from", f"{WORK}/start.npz"]
            end = self._launch(folder, program, ranks, self.optimization_timeout)
            density, cycles = _read_cycles(folder / "run")
            summary = folder / "run" / "summary.json"
            if summary.is_file():
                state = json.loads(summary.read_text(encoding="utf-8"))["end_state"]
                return Optimization(density, cycles, _stop_reason(state))
            self._forget_kernels(ranks)
            if not cycles and not end.printed(OPTIMIZATION_STARTED):
                raise self._unusable(end)
            failure = (
                f"stopped after the limit of {self.optimization_timeout:g} s"
                if end.timed_out
                else f"the optimiser ended early: {end.last_line}"
            )
            return Optimization(density, cycles, failure)

    # ------------------------------------------------------------ the container
    @contextmanager
    def _folder(self) -> Iterator[Path]:
        """A working folder. It is kept if asked for, and if the solver could not be used."""
        folder = Path(tempfile.mkdtemp(prefix="engibench-flexure3d-", dir=self.work_dir)).resolve()
        self.last_folder = folder
        keep = self.keep_files
        try:
            yield folder
        except SolverRunError:
            keep = True
            raise
        finally:
            if not keep:
                shutil.rmtree(folder, ignore_errors=True)

    def _unusable(self, end: _End) -> SolverRunError:
        why = end.error or "it ended without a result"
        if end.timed_out:
            why = "its time limit was over before the first solve"
        tail = "\n".join(end.log[-_LOG_LINES:])
        return SolverRunError(f"flexure_to did not start: {why}\nFiles: {self.last_folder}\nEnd of its output:\n{tail}")

    def _launch(self, folder: Path, program: Sequence[str], ranks: int, limit: float) -> _End:
        """Run a program in the container. Its output goes to run.log."""
        argv = command(program, ranks, limit)
        error, timed_out = "", False
        with self._lock:
            try:
                if self._execute is not None:
                    self._execute(folder, argv)
                else:
                    container.run(
                        argv,
                        self.image,
                        mounts=((str(source_dir()), SOURCE), (str(folder), WORK), (str(self._kernel_folder(ranks)), CACHE)),
                        env=CONTAINER_ENVIRONMENT,
                        sync_uid=True,
                        timeout=limit + _KILL_AFTER_S + _CONTAINER_START_S,
                    )
            except TimeoutError as ended:
                error, timed_out = str(ended), True
            except RuntimeError as ended:
                # `timeout` ends with 124, or with 137 if it had to kill the program.
                error = str(ended)
                timed_out = any(f"exit code {code}:" in error for code in (124, 137))
        path = folder / "run.log"
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        lines = [line for line in text.splitlines() if line.strip()]
        return _End(timed_out or any(solve_designs.TIMED_OUT in line for line in lines), error, lines)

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


def command(program: Sequence[str], ranks: int, limit: float) -> list[str]:
    """The command line inside the container. Its output goes to run.log in the working folder.

    Every program goes through mpiexec, also with one rank, and has a time limit.
    """
    argv = [
        *("timeout", f"--kill-after={_KILL_AFTER_S}", f"{limit:.15g}"),
        *("mpiexec", "-n", str(ranks), "bash", f"{SOURCE}/flexure_to/mpi_rank_cache.sh"),
        *program,
    ]
    return ["bash", "-c", f"exec {shlex.join(argv)} >{WORK}/run.log 2>&1"]


def write_designs(folder: Path, fields: Sequence[npt.NDArray[Any]], limits: Sequence[float]) -> None:
    """Write what `solve_designs.py` reads, and the script itself."""
    n = fields[0].shape[0]
    for name, binary in (("density", False), ("binary", True)):
        text = run_file(simulation_settings(n, binary=binary), _COMMENT)
        (folder / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")
    np.savez_compressed(folder / "designs.npz", designs=np.stack([np.asarray(field, dtype=np.float64) for field in fields]))
    task = {
        "binary": [bool(np.isin(field, (0.0, 1.0)).all()) for field in fields],
        "limits": list(limits),
        "setup_limit": SETUP_LIMIT_S,
    }
    (folder / "task.json").write_text(json.dumps(task), encoding="utf-8")
    shutil.copyfile(_SCRIPT, folder / _SCRIPT.name)


def _read_energies(report: Mapping[str, Any]) -> _Energies:
    values = {m: math.nan if report["W"].get(m) is None else float(report["W"][m]) for m in MOTIONS}
    failures = {m: failure["message"] for m, failure in report["failures"].items()}
    for motion, energy in values.items():
        if not math.isfinite(energy):
            failures.setdefault(motion, "no result")
    return _Energies(values, "; ".join(f"{m}: {' '.join(text.split())}" for m, text in failures.items()))


def _stop_reason(end_state: Mapping[str, Any]) -> str:
    """Why an optimisation stopped early, from its summary; empty if it did not."""
    if end_state["stopped"] != "failure":
        return ""
    failure = end_state["failure"]
    return f"cycle {failure['cycle']} could not be solved: {failure.get('cause') or failure.get('exception')}"


def _read_cycles(run: Path) -> tuple[npt.NDArray[np.float64] | None, list[dict[str, float]]]:
    """The density of the last cycle with a readable snapshot, and the alphas up to this cycle."""
    if not (run / "history.csv").is_file():
        return None, []
    with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
        cycles = [{m: float(row[f"alpha_{m}"]) for m in MOTIONS} for row in csv.DictReader(stream)]
    # flexure_to writes the snapshot of a cycle after its line in the history. If it is
    # stopped in between, the snapshot is missing or cut off.
    while cycles and (density := _read_snapshot(run / f"cycle_{len(cycles):03d}.npz")) is None:
        cycles.pop()
    return (density, cycles) if cycles else (None, [])


def _read_snapshot(path: Path) -> npt.NDArray[np.float64] | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            return np.asarray(data["rho_grid"], dtype=np.float64)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
