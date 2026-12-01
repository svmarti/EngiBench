# ruff: noqa: INP001  (a stand-alone script run with the host's python3, not part of a package)
"""Part B of task T01: can EngiBench's container runner launch flexure_to unchanged?

``spike_job.sh`` runs this as one Slurm batch job, with the host's ``python3`` and a
working folder that holds the link ``firedrake_2026.4.2.sif``, the image file name
``engibench.utils.container`` looks for. The script loads
``engibench/utils/container.py`` from the EngiBench clone by its path, because
``import engibench`` needs numpy, which the host Python lacks; the module itself uses
the standard library only and is not changed.

It calls ``container.run`` for six steps, each in three variants of mounts and
environment, one step at a time across the variants, so that a slow or failing step
cannot hide the others:

1. ``probe``: a shell that prints where it runs (working folder, home, /tmp, mounts,
   MPI, environment) and how long ``import firedrake`` takes;
2. ``doctor``: ``python3 -m flexure_to.cli doctor``;
3. ``run-serial``: ``flexure_to.cli run examples/fast/run.yaml`` without MPI
   (one cycle, n = 10);
4. ``run-mpi``: the same under ``mpiexec -n R`` with flexure_to's per-rank cache
   wrapper;
5. ``evaluate-serial`` and 6. ``evaluate-mpi``: ``flexure_to.cli evaluate`` on the
   run of step 3, or of step 4 if step 3 left none.

The variants:

- ``plain``: the TO_fixtures clone mounted at /flexure/src, an output folder at
  /flexure/out, ``PYTHONPATH=/flexure/src``; nothing else;
- ``cache``: as ``plain``, plus a node-local folder mounted at /flexure/cache, with
  HOME, TMPDIR and the three JIT cache variables pointing into it (the MTO2D problem
  sets HOME and TMPDIR the same way);
- ``workdir``: as ``plain``, plus ``APPTAINER_WORKDIR`` set on the host to a
  node-local folder, so that /tmp, /var/tmp and the home folder inside the container
  are on disk instead of in Apptainer's in-memory session folder.

For every attempt it records the command, mounts, environment, the apptainer command
line the runner builds, the exit status, the wall time and the last lines of output:
in ``spike_results.json`` (rewritten after every attempt), ``spike_summary.txt`` and
``attempts/NN-step-variant.log``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

IMAGE = "firedrakeproject/firedrake:2026.4.2"
SRC = "/flexure/src"
OUT = "/flexure/out"
CACHE = "/flexure/cache"
FAST_RUN = f"{SRC}/examples/fast/run.yaml"
WRAPPER = f"{SRC}/flexure_to/mpi_rank_cache.sh"
CLI = ["python3", "-m", "flexure_to.cli"]
VARIANTS = ("plain", "cache", "workdir")
STEPS = ("probe", "doctor", "run-serial", "run-mpi", "evaluate-serial", "evaluate-mpi")
TIMEOUT_S = {"probe": 300.0, "doctor": 300.0, "run": 1200.0, "evaluate": 900.0}
CACHE_SUBDIRS = ("home", "tempdir", "xdg", "pyop2", "tsfc")
TAIL_LINES = 40

PROBE = r"""set +e
echo "pwd: $(pwd)"
echo "id: $(id)"
echo "HOME=$HOME TMPDIR=${TMPDIR:-unset} PYTHONPATH=${PYTHONPATH:-unset}"
echo "-- free space"
df -h / /tmp /var/tmp "$HOME" /dev/shm 2>&1
echo "-- mounts"
awk -v h="$HOME" '$2 == "/" || $2 == h || $2 ~ /^\/(tmp|var\/tmp|dev\/shm|flexure)/ { print $1, $2, $3, $4 }' /proc/self/mounts
echo "-- MPI"
command -v mpiexec
mpiexec --version 2>&1 | head -n 3
echo "-- environment (selected)"
env | grep -E '^(OMP_|OPENBLAS_|MKL_|PYOP2_|FIREDRAKE_|XDG_|PETSC_|OMPI_|PMI|PMIX_|HYDRA_|SLURM_|APPTAINER|SINGULARITY|PYTHONPATH=|PATH=)' | sort
echo "-- python"
python3 --version
python3 -c "import time; t = time.time(); import firedrake; print('import firedrake: %.1f s' % (time.time() - t))" 2>&1 | tail -n 3
"""


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_container(engibench_dir: str) -> ModuleType:
    """Load ``engibench/utils/container.py`` from a clone without importing ``engibench``."""
    path = os.path.join(engibench_dir, "engibench", "utils", "container.py")
    spec = importlib.util.spec_from_file_location("engibench_utils_container", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_describe(path: str) -> str:
    """Return ``git describe`` of a clone, or ``?``."""
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", path, "describe", "--tags", "--always", "--dirty"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "?"


def sha256(path: str) -> str:
    """Return the SHA-256 of a file."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class Spike:
    """The attempts of one spike job and their records."""

    def __init__(self, args: argparse.Namespace, container: ModuleType) -> None:
        self.args = args
        self.container = container
        self.out = os.path.abspath(args.out)
        self.host_out = os.path.join(self.out, "out")
        self.records: list[dict[str, Any]] = []
        self.header: dict[str, Any] = {}

    # ------------------------------------------------------------ variants
    def mounts(self, variant: str) -> list[tuple[str, str]]:
        """Bind mounts (host folder, container folder) of a variant."""
        mounts = [(os.path.abspath(self.args.to_fixtures), SRC), (self.host_out, OUT)]
        if variant == "cache":
            mounts.append((os.path.join(self.args.cache_root, "cache"), CACHE))
        return mounts

    @staticmethod
    def env(variant: str) -> dict[str, str]:
        """Environment passed into the container (``--env``) for a variant."""
        env = {"PYTHONPATH": SRC}
        if variant == "cache":
            env.update(
                {
                    "HOME": f"{CACHE}/home",
                    "TMPDIR": f"{CACHE}/tempdir",
                    "XDG_CACHE_HOME": f"{CACHE}/xdg",
                    "PYOP2_CACHE_DIR": f"{CACHE}/pyop2",
                    "FIREDRAKE_TSFC_KERNEL_CACHE_DIR": f"{CACHE}/tsfc",
                }
            )
        return env

    def host_env(self, variant: str) -> dict[str, str]:
        """Environment set on the host around the runner call for a variant."""
        if variant == "workdir":
            return {"APPTAINER_WORKDIR": os.path.join(self.args.cache_root, "workdir")}
        return {}

    def prepare_folders(self) -> None:
        """Create the output, attempt-log and cache folders."""
        os.makedirs(os.path.join(self.out, "attempts"), exist_ok=True)
        for variant in VARIANTS:
            os.makedirs(os.path.join(self.host_out, variant), exist_ok=True)
        for sub in CACHE_SUBDIRS:
            os.makedirs(os.path.join(self.args.cache_root, "cache", sub), exist_ok=True)
        os.makedirs(os.path.join(self.args.cache_root, "workdir"), exist_ok=True)

    # ------------------------------------------------------------ commands
    def run_dir(self, variant: str) -> str | None:
        """Container path of the variant's finished fast run, preferring the serial one."""
        for name in ("serial", f"mpi{self.args.ranks}"):
            if os.path.isfile(os.path.join(self.host_out, variant, name, "summary.json")):
                return f"{OUT}/{variant}/{name}"
        return None

    def command(self, step: str, variant: str) -> tuple[list[str] | None, str]:
        """The command of one attempt, or None and the reason it is skipped."""
        mpi = ["mpiexec", "-n", str(self.args.ranks), "bash", WRAPPER]
        commands: dict[str, list[str]] = {
            "probe": ["bash", "-c", PROBE],
            "doctor": [*CLI, "doctor"],
            "run-serial": [*CLI, "run", FAST_RUN, "--out", f"{OUT}/{variant}/serial"],
            "run-mpi": [*mpi, *CLI, "run", FAST_RUN, "--out", f"{OUT}/{variant}/mpi{self.args.ranks}"],
        }
        if step in commands:
            return commands[step], ""
        run_dir = self.run_dir(variant)
        if run_dir is None:
            return None, "skipped: neither run step of this variant left a summary.json"
        if step == "evaluate-serial":
            return [*CLI, "evaluate", "--run", run_dir, "--out", f"{run_dir}/evaluation_serial.json"], ""
        out = f"{run_dir}/evaluation_mpi{self.args.ranks}.json"
        return [*mpi, *CLI, "evaluate", "--run", run_dir, "--out", out], ""

    def apptainer_argv(self, command: list[str], variant: str) -> list[str]:
        """The command line ``container.run`` builds for the Apptainer runtime."""
        c = self.container
        return [
            c.Apptainer.executable,
            "run",
            "--compat",
            *c._mount_args(self.mounts(variant)),  # noqa: SLF001 (to log exactly what the runner runs)
            *c._env_args(self.env(variant)),  # noqa: SLF001
            c.Apptainer.sif_filename(IMAGE),
            *command,
        ]

    def outcome_check(self, step: str, command: list[str]) -> str:
        """What the attempt left on disk: the run's summary or the evaluation report."""
        if step.startswith(("run-", "evaluate-")):
            target = command[command.index("--out") + 1]
            host = target.replace(OUT, self.host_out, 1)
            if step.startswith("run-"):
                summary = os.path.join(host, "summary.json")
                return "summary.json written" if os.path.isfile(summary) else "no summary.json"
            return f"{os.path.basename(host)} written" if os.path.isfile(host) else "no report"
        return ""

    # ------------------------------------------------------------ one attempt
    def run_captured(self, command: list[str], variant: str, timeout: float, log_path: str) -> tuple[int | str, str]:
        """Call ``container.run`` with stdout and stderr redirected to ``log_path``."""
        sys.stdout.flush()
        sys.stderr.flush()
        saved = (os.dup(1), os.dup(2))
        status: int | str = 0
        error = ""
        with open(log_path, "wb") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                self.container.run(command, IMAGE, mounts=self.mounts(variant), env=self.env(variant), timeout=timeout)
            except TimeoutError as exc:
                status, error = "timeout", str(exc)
            except RuntimeError as exc:
                match = re.search(r"exit code (-?\d+)", str(exc))
                status, error = (int(match.group(1)) if match else "error"), str(exc)
            except Exception as exc:  # noqa: BLE001 (every failure is recorded, none may stop the spike)
                status, error = "error", f"{type(exc).__name__}: {exc}"
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])
        return status, error

    def attempt(self, step: str, variant: str) -> None:
        """Run one attempt, record it, and rewrite the result files."""
        number = len(self.records) + 1
        command, reason = self.command(step, variant)
        record: dict[str, Any] = {"number": number, "step": step, "variant": variant, "started_utc": utc_now()}
        print(f"[spike] {record['started_utc']} attempt {number:02d} {step} / {variant}", flush=True)
        if command is None:
            record.update({"exit": "skipped", "seconds": 0.0, "result": reason})
            self.finish(record)
            return
        log_path = os.path.join(self.out, "attempts", f"{number:02d}-{step}-{variant}.log")
        host_env = self.host_env(variant)
        record.update(
            {
                "command": command,
                "mounts": self.mounts(variant),
                "env": self.env(variant),
                "host_env": host_env,
                "apptainer_argv": self.apptainer_argv(command, variant),
                "timeout_s": TIMEOUT_S[step.split("-", maxsplit=1)[0]],
                "log": os.path.relpath(log_path, self.out),
            }
        )
        saved_env = {key: os.environ.get(key) for key in host_env}
        os.environ.update(host_env)
        start = time.monotonic()
        try:
            status, error = self.run_captured(command, variant, record["timeout_s"], log_path)
        finally:
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        record["seconds"] = round(time.monotonic() - start, 1)
        record["exit"] = status
        record["error"] = error
        check = self.outcome_check(step, command)
        record["result"] = ("ok" if status == 0 else "failed") + (f", {check}" if check else "")
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            record["tail"] = fh.read().splitlines()[-TAIL_LINES:]
        self.finish(record)

    # ------------------------------------------------------------ records
    def finish(self, record: dict[str, Any]) -> None:
        """Store a record and rewrite spike_results.json and spike_summary.txt."""
        record["ended_utc"] = utc_now()
        self.records.append(record)
        print(f"[spike]   -> exit {record['exit']}, {record['seconds']} s, {record['result']}", flush=True)
        payload = {"header": self.header, "attempts": self.records}
        tmp = os.path.join(self.out, "spike_results.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, os.path.join(self.out, "spike_results.json"))
        with open(os.path.join(self.out, "spike_summary.txt"), "w", encoding="utf-8") as fh:
            fh.write(self.summary())

    def summary(self) -> str:
        """A plain-text table of all attempts so far."""
        lines = ["T01 Part B: flexure_to through engibench.utils.container", ""]
        lines += [f"{key}: {value}" for key, value in self.header.items()]
        lines += ["", f"{'#':>2}  {'step':<16} {'variant':<8} {'exit':>8} {'seconds':>8}  result"]
        lines += [
            f"{r['number']:02d}  {r['step']:<16} {r['variant']:<8} {r['exit']!s:>8} {r['seconds']:>8}  {r['result']}"
            for r in self.records
        ]
        return "\n".join(lines) + "\n"

    def run_all(self, steps: tuple[str, ...], on_step: Callable[[str], None] | None = None) -> None:
        """Run every step for every variant, one step at a time."""
        for step in steps:
            if on_step is not None:
                on_step(step)
            for variant in VARIANTS:
                self.attempt(step, variant)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="the job's folder; results are written here")
    parser.add_argument("--engibench", required=True, help="EngiBench clone that holds engibench/utils/container.py")
    parser.add_argument("--to-fixtures", required=True, help="TO_fixtures clone, mounted at /flexure/src")
    parser.add_argument("--cache-root", required=True, help="node-local folder for the cache and workdir variants")
    parser.add_argument("--ranks", type=int, default=4, help="ranks for the mpiexec attempts (default 4)")
    parser.add_argument("--steps", default=",".join(STEPS), help="comma-separated subset of the steps (for tests)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the spike; return 0 when every attempt was recorded, whatever its outcome."""
    args = parse_args(argv)
    steps = tuple(s for s in args.steps.split(",") if s)
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        print(f"container_spike.py: unknown steps {unknown}", file=sys.stderr)
        return 2
    container = load_container(args.engibench)
    sif = container.Apptainer.sif_filename(IMAGE)
    if not os.path.exists(sif):
        # Without the file the runner would try to pull the image, which a compute node cannot.
        print(f"container_spike.py: {sif} not found in {os.getcwd()}; spike_job.sh links it", file=sys.stderr)
        return 2
    runtime = container.RUNTIME
    spike = Spike(args, container)
    spike.header = {
        "started_utc": utc_now(),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "runtime": None if runtime is None else runtime.name,
        "runner": os.path.join(args.engibench, "engibench", "utils", "container.py"),
        "runner_sha256": sha256(os.path.join(args.engibench, "engibench", "utils", "container.py")),
        "engibench": git_describe(args.engibench),
        "to_fixtures": git_describe(args.to_fixtures),
        "image": IMAGE,
        "image_link": f"{sif} -> {os.path.realpath(sif)}",
        "ranks": args.ranks,
        "variants": ", ".join(VARIANTS),
    }
    spike.prepare_folders()
    spike.run_all(steps, on_step=lambda step: print(f"[spike] {utc_now()} == step {step}", flush=True))
    print(spike.summary(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
