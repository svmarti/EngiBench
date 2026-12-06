# ruff: noqa: INP001  (a stand-alone script for one batch job, not part of a package)
"""Simulate a file of designs with `Flexure3D.simulate_batch`, several containers at once.

`eval_job.sh` runs this in a batch job with the Python environment that has EngiBench installed.

The file is an .npz with

    designs   shape (number, n, n, n), values from 0 to 1
    targets   shape (number, 6), the target of every design in the order of MOTIONS
    names     one name per design
    known     shape (number, 6), the response that a design must have, or NaN. Optional
    info      a text about the file, as JSON. Optional

Results, in the folder given by --out:

    design-0000.json, ...   all fields of the result of one design, with its name, index and target
    results.txt             progress, and a summary at the end
    workers/<k>/            the working folder of one container after the other

Each design is simulated with `discrete=True`. Designs that have a result are left out, so the same
command continues a job that was stopped. The exit code is 0 if every design has a result and the
known responses are met. A design that cannot be solved has a result too, which says so.
"""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, TYPE_CHECKING
import warnings

import numpy as np

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.runner import FlexureRunner
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import CONTAINER_IMAGE

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

KNOWN_RTOL = 1e-4
"""How far a response may be from a known one: 100 times the tolerance of the linear solver for 0/1 designs."""

DESIGN_LIMIT_S = 900.0
"""Time limit of one design. The slowest stored design took 36 s with 4 ranks."""

IMAGE_FILE = "firedrake_2026.4.2.sif"
"""The name of the image that EngiBench looks for in the working folder."""

_problem: Flexure3D | None = None
"""The problem object of a worker process. It keeps the compiled kernels from call to call."""


def thread_siblings(cpu: int) -> str:
    """The CPUs of the core that `cpu` belongs to, as Linux lists them; the CPU itself where Linux does not say."""
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return path.read_text(encoding="ascii").strip() if path.is_file() else str(cpu)


def core_groups(cpus: Sequence[int], groups: int, siblings: Callable[[int], str] = thread_siblings) -> list[set[int]]:
    """Divide CPUs into groups that share no core and hold the same number of CPUs.

    Every group gets the same number of cores, the cores with the most given CPUs first. If the cores
    of the groups hold different numbers of CPUs (part of a core given, or cores with different numbers
    of threads), every group keeps as many as the smallest, the first thread of each core first. One
    empty set per group if there are fewer cores than groups.
    """
    cores: dict[str, list[int]] = {}
    for cpu in sorted(cpus):
        cores.setdefault(siblings(cpu), []).append(cpu)
    size = len(cores) // groups
    if size == 0:
        return [set() for _ in range(groups)]
    members = sorted(cores.values(), key=len, reverse=True)
    divided = [members[k * size : (k + 1) * size] for k in range(groups)]
    threads = [[core[t] for t in range(len(group[0])) for core in group if t < len(core)] for group in divided]
    keep = min(len(group) for group in threads)
    return [set(group[:keep]) for group in threads]


def start_worker(out: str, queue: Any, ranks: int) -> None:
    """Prepare a worker process: its own cores, its own working folder and its own problem object."""
    global _problem  # noqa: PLW0603  (the state of a worker process)
    number, cpus = queue.get()
    if cpus:
        # The solver processes inherit this. eval_job.sh tells MPI not to choose cores itself.
        os.sched_setaffinity(0, cpus)
    folder = Path(out) / "workers" / str(number)
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / IMAGE_FILE
    if not image.exists() and (Path(out) / IMAGE_FILE).exists():
        image.symlink_to((Path(out) / IMAGE_FILE).resolve())
    os.chdir(folder)
    warnings.filterwarnings("ignore", module="engibench")
    _problem = Flexure3D(ranks=ranks, runner=FlexureRunner(CONTAINER_IMAGE, timeout=DESIGN_LIMIT_S))


def plain(value: Any) -> Any:
    """A value as JSON has it; NaN becomes null."""
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return value.item() if isinstance(value, np.generic) else value


def solve(file: str, out: str, chunk: list[int]) -> tuple[list[int], float]:
    """Simulate some designs of the file and write their results. Returns them and the time it took."""
    assert _problem is not None
    start = time.time()
    with np.load(file, allow_pickle=False) as data:
        designs, targets, names = data["designs"][chunk].astype(np.float32), data["targets"][chunk], data["names"][chunk]
    goals = [{f"alpha_{m}": float(t) for m, t in zip(MOTIONS, target, strict=True)} for target in targets]
    results = _problem.simulate_batch(designs, targets=goals)
    seconds = time.time() - start
    for index, name, goal, result in zip(chunk, names, goals, results, strict=True):
        record = {
            "index": index,
            "name": str(name),
            "target": goal,
            **plain(dataclasses.asdict(result)),
            "seconds_per_design": seconds / len(chunk),
            "designs_in_container": len(chunk),
        }
        path = Path(out) / f"design-{index:04d}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        temporary.replace(path)
    return chunk, seconds


def read_results(out: Path, number: int) -> list[dict[str, Any] | None]:
    """The result of every design, or None."""
    paths = [out / f"design-{k:04d}.json" for k in range(number)]
    return [json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None for path in paths]


def known_difference(results: Sequence[dict[str, Any] | None], known: npt.NDArray[np.float64]) -> dict[str, float]:
    """The largest relative difference from the known response, for the designs that have one."""
    out = {}
    for result, expected in zip(results, known, strict=True):
        if result is not None and not np.isnan(expected).any():
            alphas = np.array([math.nan if result["alpha"][m] is None else result["alpha"][m] for m in MOTIONS])
            difference = float(np.max(np.abs(alphas / expected - 1.0)))
            out[result["name"]] = math.inf if math.isnan(difference) else difference
    return out


def summary(results: Sequence[dict[str, Any] | None], known: npt.NDArray[np.float64]) -> tuple[list[str], bool]:
    """What the job reached, and whether everything is as it should be."""
    done = [r for r in results if r is not None]
    lines = [
        f"results          {len(done)} of {len(results)} designs",
        f"solved           {sum(r['solve_complete'] for r in done)} of {len(done)}",
        f"print check      {sum(r['printable'] for r in done)} of {len(done)} pass",
    ]
    if done:
        lines.append(f"alpha_error      median {np.median([r['objective_values'][0] for r in done]):.3f}")
        lines.append(f"time per design  {np.mean([r['seconds_per_design'] for r in done]):.1f} s in one container")
    ok = len(done) == len(results)
    for name, difference in known_difference(results, known).items():
        good = difference <= KNOWN_RTOL
        ok = ok and good
        lines.append(f"known response   {name}: largest difference {difference:.1e}  {'OK' if good else 'WRONG'}")
    lines.append(f"verdict          {'OK' if ok else 'NOT COMPLETE OR WRONG'}")
    return lines, ok


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--designs", type=Path, required=True, help="the file with the designs")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the results")
    parser.add_argument("--workers", type=int, default=4, help="number of containers at once")
    parser.add_argument("--ranks", type=int, default=4, help="MPI processes in each")
    args = parser.parse_args(argv)
    file, out = args.designs.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with np.load(file, allow_pickle=False) as data:
        number = len(data["designs"])
        known = data["known"] if "known" in data else np.full((number, len(MOTIONS)), np.nan)

    def say(text: str) -> None:
        line = f"{time.strftime('%H:%M:%S', time.gmtime())} {text}"
        print(line, flush=True)
        with (out / "results.txt").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    missing = [k for k, result in enumerate(read_results(out, number)) if result is None]
    workers = min(args.workers, max(1, len(missing)))
    size = max(1, min(16, len(missing) // (4 * workers)))
    chunks = [missing[k : k + size] for k in range(0, len(missing), size)]
    say(f"{number} designs, {len(missing)} without a result; {workers} containers at once with {args.ranks} ranks each")
    start, errors = time.time(), 0
    if chunks:
        groups = [set[int]() for _ in range(workers)]
        if hasattr(os, "sched_getaffinity"):
            groups = core_groups(sorted(os.sched_getaffinity(0)), workers)
        say(f"cores of the containers: {' / '.join(','.join(map(str, sorted(group))) or 'any' for group in groups)}")
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        for item in enumerate(groups):
            queue.put(item)
        with ProcessPoolExecutor(workers, context, start_worker, (str(out), queue, args.ranks)) as pool:
            futures = [pool.submit(solve, str(file), str(out), chunk) for chunk in chunks]
            done = 0
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                error = future.exception()
                if error is None:
                    chunk, seconds = future.result()
                    done += len(chunk)
                    say(f"{done} of {len(missing)} done; {len(chunk)} designs in {seconds:.0f} s")
                else:
                    errors += 1
                    say(f"ERROR: {type(error).__name__}: {error}")
                    # The solver itself does not work. The other designs would fail in the same way.
                    for other in futures:
                        other.cancel()
        wall = time.time() - start
        say(f"wall time {wall:.0f} s, {wall / max(1, done):.1f} s per design")
    lines, ok = summary(read_results(out, number), known)
    for line in lines:
        say(line)
    return 0 if ok and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
