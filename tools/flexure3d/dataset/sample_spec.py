"""One dataset sample as a request, and the flexure_to run file that asks for it.

A `SampleSpec` names what a sample is asked to be: the compliant motions with
their caps, the mesh, the regime, the number of cycles, the MPI ranks, the
starting design, the cutoff of the discrete design, and free-form solver
overrides. Everything else comes from the production settings below.
`SampleSpec.run_settings` turns it into flexure_to settings, and
`SampleSpec.run_file` into a run file. The run file states the request and the
settings that differ from flexure_to's defaults; flexure_to resolves the rest
and writes the resolved file into the run folder.

A `Batch` is the list of samples that one call of `submit_batch.sh` submits,
read from a JSON file (`load_batch`):

    {
      "batch": "t03",                  folder name below $FLEXURE_SCRATCH
      "time_limit": "04:00:00",        per array task (default 04:00:00)
      "mem_per_rank": "3G",            (default 3G)
      "max_running": 20,               array tasks running at once (default 4)
      "log_linear_solves": true,       print the iterations of every forward solve
                                       into the job log (default false)
      "reevaluate": ["tz-c05"],        samples whose discrete design is solved again
                                       as mirrored and swapped copies
      "transforms": ["mirror_x"],      which copies (default: all of TRANSFORMS)
      "reuse_runs": "t02",             take the finished runs from this earlier
                                       batch instead of optimising (default: no)
      "samples": [
        {"sample_id": "tz-c05", "caps": {"tz": 0.05}},
        {"sample_id": "rx-c10", "caps": {"rx": 0.1}, "note": "another cap"}
      ]
    }

A sample needs `sample_id` and `caps`; the other `SampleSpec` fields are listed
only where they differ from the production default.

This module needs only the standard library, because `submit_batch.sh` runs it
with the login node's bare Python:

    python3 -m dataset.sample_spec info BATCH.json
    python3 -m dataset.sample_spec list BATCH.json
    python3 -m dataset.sample_spec verify BATCH.json ROOT
    python3 -m dataset.sample_spec write BATCH.json ROOT ID...
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from dataclasses import MISSING
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

MOTIONS = ("tx", "ty", "tz", "rx", "ry", "rz")
REGIMES = ("linear", "finite")
INITIAL_DESIGNS = ("solid", "uniform", "hollow_cube", "random")

SWAP_XY = {"tx": "ty", "ty": "tx", "rx": "ry", "ry": "rx"}
"""What becomes of a motion when x and y are exchanged; tz and rz stay."""

TRANSFORMS = ("mirror_x", "mirror_y", "mirror_z", "swap_xy")
"""The symmetries of the cube under which a design can be solved again (`symmetry.py`)."""

CUBE_SIZE_MM = 40.0
FILTER_RADIUS_MM = 4.0
"""Physical filter radius; flexure_to wants it in elements, so it scales with n."""

INACTIVE_CAP = 0.05
"""Filler for the caps of the stiff motions (flexure_to's default; not active)."""

PRODUCTION_SETTINGS: dict[str, Any] = {
    "material.preset": "fibreflex40d",
    # Every motion is loaded to the same fixed amplitude in every cycle: the
    # target equals flexure_to's cycle-1 load, and the climb is off.
    "motion.translation_load_mm": 2.0,
    "motion.rotation_load_rad": 0.1,
    "motion.ceiling_climb_trans_mm": 0.0,
    "motion.ceiling_climb_rot_rad": 0.0,
    # Load reductions after a failed solve stay enabled; the row counts them.
    "motion.ceiling_reduce_trans_mm": 0.5,
    "motion.ceiling_reduce_rot_rad": 0.02,
    "motion.ceiling_floor_trans_mm": 0.0,
    "motion.ceiling_floor_rot_rad": 0.0,
    "motion.w0_grid_rot_rad": 0.02,
}
"""The decided production settings that differ from flexure_to 1.5.2's defaults.

The ones that depend on the request (mesh, filter radius, caps, cycles) are in
`run_settings`, the ones that depend on the regime in `_REGIME_SETTINGS`.
"""

_REGIME_SETTINGS: dict[str, dict[str, Any]] = {
    "linear": {
        "material.geometric_nonlinear": False,
        "material.material_nonlinear": False,
        # One load increment per motion. The response is proportional to the load,
        # so flexure_to's five increments give the same result for more time. It
        # still halves the increment when a solve fails.
        "solver.ramp_dt0": 1.0,
        "solver.ramp_dt_max": 1.0,
    },
    "finite": {},
}

_SECTIONS = ("mesh", "material", "motion", "optimise", "solver")

_REQUEST_KEYS = frozenset(
    {
        "mesh.n",
        "material.geometric_nonlinear",
        "material.material_nonlinear",
        "motion.compliant_dofs",
        "optimise.se_constraints",
        "optimise.initial_design",
        "optimise.n_cycles",
    }
)
"""Settings a spec field owns. Overriding them would make the row state a false request."""

_SUMMARISED = ("n", "regime", "cycles", "ranks", "cutoff")

_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_RESERVED_IDS = ("logs", "submissions")
"""Folders `submit_batch.sh` creates next to the sample folders."""
_TIME_PATTERN = re.compile(r"(\d{2}):([0-5]\d):([0-5]\d)")
_MEM_PATTERN = re.compile(r"[1-9]\d*[MG]")


class SpecError(ValueError):
    """A sample or batch description that cannot be used."""


def _require(condition: object, message: str) -> None:
    if not condition:
        raise SpecError(message)


def class_name(compliant: Iterable[str]) -> str:
    """The class of a set of compliant motions, for example "tx-ry".

    The cube is the same in x and y, so exchanging them turns a set into an
    equivalent one. Both belong to one class, which has the name of the one that
    comes first in the order of `MOTIONS`: {ty, rx} belongs to "tx-ry".
    """
    motions = list(compliant)
    order = sorted(MOTIONS.index(m) for m in motions)
    swapped = sorted(MOTIONS.index(SWAP_XY.get(m, m)) for m in motions)
    return "-".join(MOTIONS[i] for i in min(order, swapped))


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class SampleSpec:
    """One requested sample.

    `caps` maps each compliant motion to its cap on alpha. `block` is the number of
    the production block the sample belongs to, None outside of production. Like the
    name, it is not a part of the request (`request_id`).
    """

    sample_id: str
    caps: dict[str, float]
    n: int = 32
    regime: str = "linear"
    cycles: int = 80
    ranks: int = 16
    initial_design: str = "solid"
    seed: int | None = None
    cutoff: float = 0.5
    overrides: dict[str, Any] = field(default_factory=dict)
    block: int | None = None
    note: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        """Check every field and put the caps in the order of `MOTIONS`."""
        _require(
            isinstance(self.sample_id, str)
            and _ID_PATTERN.fullmatch(self.sample_id)
            and self.sample_id not in _RESERVED_IDS,
            f"sample_id must be letters, digits, '_' or '-' (at most 64) and not one of {_RESERVED_IDS}, got {self.sample_id!r}",
        )
        where = f"sample {self.sample_id}: "
        _require(isinstance(self.caps, dict) and self.caps, where + "caps must name at least one motion")
        unknown = sorted(set(self.caps) - set(MOTIONS))
        _require(not unknown, where + f"unknown motion(s) {unknown}; valid: {list(MOTIONS)}")
        _require(len(self.caps) < len(MOTIONS), where + "at least one motion must stay stiff")
        for motion, cap in self.caps.items():
            _require(_is_number(cap) and 0 < cap <= 1, where + f"cap of {motion} must lie in (0, 1], got {cap!r}")
        object.__setattr__(self, "caps", {m: float(self.caps[m]) for m in MOTIONS if m in self.caps})
        for name, low in (("n", 2), ("cycles", 1), ("ranks", 1)):
            value = getattr(self, name)
            _require(_is_int(value) and value >= low, where + f"{name} must be a whole number >= {low}, got {value!r}")
        _require(self.regime in REGIMES, where + f"regime must be one of {REGIMES}, got {self.regime!r}")
        _require(
            self.initial_design in INITIAL_DESIGNS,
            where + f"initial_design must be one of {INITIAL_DESIGNS}, got {self.initial_design!r}",
        )
        if self.initial_design == "random":
            _require(_is_int(self.seed), where + "a random start needs a whole-number seed")
        else:
            _require(self.seed is None, where + f"a seed has no effect on the {self.initial_design!r} start")
        _require(_is_number(self.cutoff) and 0 < self.cutoff < 1, where + f"cutoff must lie in (0, 1), got {self.cutoff!r}")
        _require(isinstance(self.overrides, dict), where + "overrides must map 'section.setting' to a value")
        for key in self.overrides:
            section, _, setting = str(key).partition(".")
            _require(
                section in _SECTIONS and setting,
                where + f"override {key!r} is not of the form section.setting with a section from {_SECTIONS}",
            )
            _require(key not in _REQUEST_KEYS, where + f"override {key!r} belongs to a spec field; set that field instead")
            _require(
                self.seed is None or key != "optimise.initial_design_params",
                where + "the random start takes its parameters from seed, not from an override",
            )
        _require(
            self.block is None or (_is_int(self.block) and self.block >= 1),
            where + f"block must be a whole number >= 1, got {self.block!r}",
        )
        _require(isinstance(self.note, str), where + "note must be text")

    @property
    def compliant(self) -> tuple[str, ...]:
        """The compliant motions, in the order of `MOTIONS`."""
        return tuple(self.caps)

    @property
    def summary(self) -> str:
        """The request in one line, without what has its default."""
        start = self.initial_design if self.seed is None else f"{self.initial_design} start, seed {self.seed}"
        parts = [" ".join(f"{m}={cap:g}" for m, cap in self.caps.items())]
        parts += [start] if start != "solid" else []
        parts += [
            f"{f.name}={getattr(self, f.name)}"
            for f in fields(self)
            if f.name in _SUMMARISED and getattr(self, f.name) != f.default
        ]
        parts += [f"{key}={value}" for key, value in self.overrides.items()]
        return ", ".join(parts)

    def run_settings(self) -> dict[str, Any]:
        """The flexure_to settings of this sample, as dotted keys.

        The request, the production settings and the overrides, which win. A key
        that is missing keeps flexure_to's default.
        """
        settings: dict[str, Any] = {
            "mesh.n": self.n,
            "mesh.filter_radius": FILTER_RADIUS_MM * self.n / CUBE_SIZE_MM,
            "motion.compliant_dofs": list(self.compliant),
            "optimise.se_constraints": [self.caps.get(m, INACTIVE_CAP) for m in MOTIONS],
            "optimise.n_cycles": self.cycles,
            "optimise.initial_design": self.initial_design,
            **_REGIME_SETTINGS[self.regime],
            **PRODUCTION_SETTINGS,
        }
        if self.seed is not None:
            settings["optimise.initial_design_params"] = {"seed": float(self.seed)}
        settings.update(self.overrides)
        return settings

    @property
    def request_id(self) -> str:
        """A short hash of everything that defines the request, without the sample's name.

        Two samples with the same value ask for the same design, so their
        differences are the variation between repeated runs.
        """
        request = {"settings": as_floats(self.run_settings()), "ranks": self.ranks, "cutoff": self.cutoff}
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:12]

    def run_file(self) -> str:
        """The flexure_to run file (YAML) for this sample."""
        lines = [f"# Sample {self.sample_id}, written by sample_spec.py. Settings not listed keep flexure_to's defaults."]
        settings = self.run_settings()
        for section in _SECTIONS:
            entries = {key.partition(".")[2]: value for key, value in settings.items() if key.startswith(section + ".")}
            if entries:
                lines.append(f"{section}:")
                lines.extend(f"  {name}: {_yaml(value)}" for name, value in entries.items())
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        """The spec as JSON data, without the fields that have their default."""
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            default = f.default_factory() if f.default_factory is not MISSING else f.default
            if value != default:
                out[f.name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SampleSpec:
        """Read a spec from JSON data; unknown and missing fields are errors."""
        _require(isinstance(data, dict), f"a sample must be a JSON object, got {data!r}")
        known = {f.name for f in fields(cls)}
        label = data.get("sample_id", "?")
        unknown = sorted(set(data) - known)
        _require(not unknown, f"sample {label}: unknown field(s) {unknown}; valid: {sorted(known)}")
        missing = [name for name in ("sample_id", "caps") if name not in data]
        _require(not missing, f"sample {label}: missing field(s) {missing}")
        return cls(**data)


def as_floats(value: Any) -> Any:
    """A setting with tuples as lists and whole numbers as floats, for comparison."""
    if isinstance(value, list | tuple):
        return [as_floats(item) for item in value]
    if isinstance(value, dict):
        return {key: as_floats(item) for key, item in value.items()}
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _yaml(value: Any) -> str:
    """One value in YAML flow style, as flexure_to's YAML 1.1 loader reads it back."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        _require(math.isfinite(value), f"a setting must be finite, got {value!r}")
        text = repr(value)
        # YAML 1.1 reads 1e-06 as text: the mantissa needs a decimal point.
        mantissa, exponent, power = text.partition("e")
        return f"{mantissa}.0e{power}" if exponent and "." not in mantissa else text
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_yaml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(key))}: {_yaml(item)}" for key, item in value.items()) + "}"
    raise SpecError(f"cannot write {value!r} into a run file")


@dataclass(frozen=True)
class Batch:
    """The samples one call of `submit_batch.sh` submits as one Slurm job array."""

    batch: str
    samples: tuple[SampleSpec, ...]
    time_limit: str = "04:00:00"
    mem_per_rank: str = "3G"
    max_running: int = 4
    log_linear_solves: bool = False
    reevaluate: tuple[str, ...] = ()
    transforms: tuple[str, ...] = TRANSFORMS
    reuse_runs: str = ""

    def __post_init__(self) -> None:
        """Check the job settings, and that the samples fit into one array."""
        _require(
            isinstance(self.batch, str) and _ID_PATTERN.fullmatch(self.batch),
            f"batch must be letters, digits, '_' or '-' (at most 64), got {self.batch!r}",
        )
        _require(self.samples, "the batch has no samples")
        repeated = sorted(i for i, count in Counter(s.sample_id for s in self.samples).items() if count > 1)
        _require(not repeated, f"sample_id given twice: {repeated}")
        ranks = sorted({s.ranks for s in self.samples})
        _require(len(ranks) == 1, f"all samples of a batch need the same ranks (one job array), got {ranks}")
        _require(
            isinstance(self.time_limit, str) and _TIME_PATTERN.fullmatch(self.time_limit),
            f"time_limit must be HH:MM:SS, got {self.time_limit!r}",
        )
        _require(
            isinstance(self.mem_per_rank, str) and _MEM_PATTERN.fullmatch(self.mem_per_rank),
            f"mem_per_rank must look like 3G, got {self.mem_per_rank!r}",
        )
        _require(
            _is_int(self.max_running) and self.max_running >= 1,
            f"max_running must be a whole number >= 1, got {self.max_running!r}",
        )
        _require(
            isinstance(self.log_linear_solves, bool),
            f"log_linear_solves must be true or false, got {self.log_linear_solves!r}",
        )
        absent = sorted(set(self.reevaluate) - {s.sample_id for s in self.samples})
        _require(not absent, f"reevaluate names unknown sample(s) {absent}")
        _require(
            self.transforms
            and len(set(self.transforms)) == len(self.transforms)
            and set(self.transforms) <= set(TRANSFORMS),
            f"transforms must be a list of different names from {TRANSFORMS}, got {list(self.transforms)}",
        )
        _require(
            isinstance(self.reuse_runs, str)
            and (not self.reuse_runs or _ID_PATTERN.fullmatch(self.reuse_runs))
            and self.reuse_runs != self.batch,
            f"reuse_runs must name another batch, got {self.reuse_runs!r}",
        )

    @property
    def time_limit_s(self) -> int:
        """The time limit in seconds."""
        hours, minutes, seconds = (int(part) for part in self.time_limit.split(":"))
        return 3600 * hours + 60 * minutes + seconds


def _read_json(path: Path | str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecError(f"cannot read {path}: {exc}") from exc


def load_batch(path: Path | str) -> Batch:
    """Read and check a batch file."""
    data = _read_json(path)
    _require(isinstance(data, dict), f"{path}: a batch file must hold one JSON object")
    known = {f.name for f in fields(Batch)}
    unknown = sorted(set(data) - known)
    _require(not unknown, f"{path}: unknown key(s) {unknown}; valid: {sorted(known)}")
    _require("batch" in data and isinstance(data.get("samples"), list), f"{path}: needs 'batch' and a list 'samples'")
    lists = [name for name in ("reevaluate", "transforms") if name in data]
    for name in lists:
        _require(isinstance(data[name], list), f"{path}: {name} must be a list of names")
    samples = tuple(SampleSpec.from_dict(entry) for entry in data["samples"])
    return Batch(**{**data, **{name: tuple(data[name]) for name in lists}, "samples": samples})


def load_spec(path: Path | str) -> SampleSpec:
    """Read one sample's `spec.json`."""
    return SampleSpec.from_dict(_read_json(path))


def verify_sample(spec: SampleSpec, folder: Path) -> bool:
    """Whether a sample folder already holds this request.

    False if it holds none. A folder with another request under the same id is an
    error: its run would be resumed, or its row taken, for the wrong spec.
    """
    if not (folder / "spec.json").exists():
        return False
    run_path = folder / "input.yaml"
    _require(
        load_spec(folder / "spec.json") == spec
        and run_path.is_file()
        and run_path.read_text(encoding="utf-8") == spec.run_file(),
        f"sample {spec.sample_id}: {folder} already holds a different request under this id. "
        "Give the changed sample a new sample_id.",
    )
    return True


def write_sample(spec: SampleSpec, folder: Path) -> str:
    """Write `spec.json` and `input.yaml` into a sample folder; returns "new" or "unchanged"."""
    if verify_sample(spec, folder):
        return "unchanged"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input.yaml").write_text(spec.run_file(), encoding="utf-8", newline="\n")
    (folder / "spec.json").write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8", newline="\n")
    return "new"


def _command(args: argparse.Namespace) -> None:
    batch = load_batch(args.batch_file)
    if args.command == "info":
        values = {
            "batch": batch.batch,
            "ranks": batch.samples[0].ranks,
            "time_limit": batch.time_limit,
            "time_limit_s": batch.time_limit_s,
            "mem_per_rank": batch.mem_per_rank,
            "max_running": batch.max_running,
            "log_linear_solves": int(batch.log_linear_solves),
            "reevaluate": " ".join(batch.reevaluate),
            "transforms": " ".join(batch.transforms),
            "reuse_runs": batch.reuse_runs,
        }
        for name, value in values.items():
            print(f"{name}\t{value}")
    elif args.command == "list":
        for spec in batch.samples:
            print(f"{spec.sample_id}\t{spec.cutoff!r}\t{spec.summary}")
    elif args.command == "verify":
        for spec in batch.samples:
            verify_sample(spec, args.root / spec.sample_id)
    else:
        by_id = {spec.sample_id: spec for spec in batch.samples}
        absent = sorted(set(args.ids) - set(by_id))
        _require(not absent, f"{args.batch_file} has no sample(s) {absent}")
        for sample_id in args.ids:
            print(f"{sample_id}\t{write_sample(by_id[sample_id], args.root / sample_id)}")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line used by `submit_batch.sh`; see the module text."""
    parser = argparse.ArgumentParser(prog="python3 -m dataset.sample_spec", description="Read a batch file.")
    commands = parser.add_subparsers(dest="command", required=True)
    info = commands.add_parser("info", help="print the job settings, one 'name<TAB>value' per line")
    listing = commands.add_parser("list", help="print 'sample_id<TAB>cutoff<TAB>request', one line per sample")
    verify = commands.add_parser("verify", help="check that no folder ROOT/ID/ holds a different request")
    write = commands.add_parser("write", help="write spec.json and input.yaml into ROOT/ID/ for every ID")
    for command in (info, listing, verify, write):
        command.add_argument("batch_file")
    for command in (verify, write):
        command.add_argument("root", type=Path)
    write.add_argument("ids", nargs="+", metavar="ID")
    args = parser.parse_args(argv)
    try:
        _command(args)
    except SpecError as exc:
        print(f"sample_spec: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
