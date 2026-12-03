"""Draw the requests of the production runs, one batch file per block.

A block is a batch of 100 samples that is balanced over the classes of compliant
sets and spread over the caps, so the dataset can be cut after any block. A `Plan`
holds everything that can be chosen:

  - the classes: sets of compliant motions, without the ones that are the x-y swap of
    another (`sample_spec.class_name`);
  - how many requests of each class a block has, and how many of them it has once more
    under a second name, to measure how well a run repeats;
  - the caps of the compliant motions, each evenly spread on a logarithmic scale;
  - a solid start for one half of the requests of a class and a random one for the
    other half.

The defaults are the plan of block 1: the 25 classes of one to three motions. From
block 2 on `specs/plans/from_block002.json` applies, with the 38 classes of one to five
motions and another mix.

The caps of a class are consecutive points of a scrambled Sobol sequence, one
dimension per motion. A block continues where the one before it stopped. Any number
of blocks is therefore well spread, and no point comes twice. Every 2, 4, 8, ... points
of a class that start at a multiple of this number divide the range of every cap into
as many equal parts (on the logarithmic scale) and have one point in each part.

The master seed and the number of a block determine it completely. The random
numbers come from SHA-256, so they do not depend on the version of a library.

A changed plan can follow an earlier one: `first_block` is the first block that it
covers, and `used` says how many points of each class the earlier blocks have taken.

    python3 -m dataset.sampler BLOCK... --out-dir SPECS [--plan PLAN.json]

writes SPECS/block<NNN>.json for every BLOCK. PLAN.json holds the fields of `Plan`
that differ from their defaults, for example {"cap_ranges": {"2": [0.04, 0.3]}}.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
import hashlib
import itertools
import json
from pathlib import Path
import sys
from typing import Any, TYPE_CHECKING

from engibench.problems.flexure3d.model.settings import MOTIONS

from .sample_spec import Batch
from .sample_spec import class_name
from .sample_spec import SampleSpec
from .sample_spec import SpecError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

_BITS = 32
_SOBOL_PARAMETERS = ((0, 0, ()), (1, 0, (1,)), (2, 1, (1, 3)), (3, 1, (1, 3, 1)), (3, 2, (1, 1, 1)))
"""Degree, coefficients and first direction numbers of the first five dimensions, from
Joe and Kuo, "Constructing Sobol sequences with better two-dimensional projections"
(2008). One for every motion that can be compliant."""

_MAX_SEED = 99_999_999

_FEW, _MANY = 2, 4
REPEAT_GROUPS: dict[str, Callable[[SampleSpec], bool]] = {
    "solid-tz-1-2": lambda spec: _solid_tz(spec) and len(spec.caps) <= _FEW,
    "solid-tz-3-5": lambda spec: _solid_tz(spec) and len(spec.caps) > _FEW,
    "sets-of-4-5": lambda spec: len(spec.caps) >= _MANY,
}
"""Requests that a plan can ask to repeat (`Plan.repeats_from`).

With a solid start and a compliant `tz`, a run often starts symmetric and loses its
symmetry on the way. Rounding errors then decide in which direction, so these runs
repeat worst.
"""


def _solid_tz(spec: SampleSpec) -> bool:
    return spec.initial_design == "solid" and "tz" in spec.caps


def all_classes(largest: int = 3) -> tuple[str, ...]:
    """The names of all classes with at most `largest` compliant motions, small sets first."""
    sets = itertools.chain.from_iterable(itertools.combinations(MOTIONS, size) for size in range(1, largest + 1))
    return tuple(dict.fromkeys(class_name(s) for s in sets))


@dataclass(frozen=True)
class Plan:
    """What a block consists of.

    The keys of `per_class`, `cap_ranges` and `used` are numbers of compliant motions
    ("1", "2", "3") or names of classes ("tx-ry"). The name of a class wins.

    `repeats` is the number of repeated requests. `repeats_from` says how many of them
    at least come from a group (`REPEAT_GROUPS`); the groups are drawn one after the other.

    `balanced_starts`: one half of the requests of a class in every block starts from a
    random design. If their number is odd, the blocks take turns in having one solid or
    one random start more. Without it, a rule that follows the number of the request
    gives both starts the same share over the blocks, but not in each of them.
    """

    master_seed: int = 2026
    classes: tuple[str, ...] = field(default_factory=all_classes)
    per_class: Mapping[str, int] = field(default_factory=lambda: {"1": 2, "2": 4, "3": 4})
    cap_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {"1": (0.02, 0.30), "2": (0.05, 0.30), "3": (0.05, 0.30)}
    )
    repeats: int = 8
    repeats_from: Mapping[str, int] = field(default_factory=dict)
    random_starts: bool = True
    balanced_starts: bool = False
    log_linear_solves: bool = False
    max_running: int = 20
    first_block: int = 1
    used: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that every class is known and has a number of requests and a cap range."""
        if len(set(self.classes)) != len(self.classes) or not self.classes:
            raise SpecError("classes must be a list of different names")
        for name in self.classes:
            motions = name.split("-")
            if not set(motions) <= set(MOTIONS) or class_name(motions) != name:
                raise SpecError(
                    f"{name!r} is not the name of a class; a class is named like 'tx-ry', see sample_spec.class_name"
                )
            if len(motions) >= len(MOTIONS):
                raise SpecError(f"class {name}: at least one motion must stay stiff")
            if self.count(name) < 0 or self.points_before(name, self.first_block) < 0:
                raise SpecError(f"class {name}: the numbers of requests must not be negative")
            low, high = self.cap_range(name)
            if not 0 < low < high <= 1:
                raise SpecError(f"class {name}: the cap range must satisfy 0 < low < high <= 1, got {low} to {high}")
        if not 0 <= self.repeats <= sum(self.count(name) for name in self.classes):
            raise SpecError(f"repeats must lie between 0 and the number of requests in a block, got {self.repeats}")
        unknown = sorted(set(self.repeats_from) - set(REPEAT_GROUPS))
        if unknown or sum(self.repeats_from.values()) > self.repeats:
            raise SpecError(f"repeats_from must name groups of {list(REPEAT_GROUPS)} and at most {self.repeats} requests")

    def _lookup(self, table: Mapping[str, Any], name: str, default: Any = None) -> Any:
        value = table.get(name, table.get(str(len(name.split("-"))), default))
        if value is None:
            raise SpecError(f"class {name}: the plan has no entry for it or for its number of motions")
        return value

    def count(self, name: str) -> int:
        """Requests of this class in every block."""
        return int(self._lookup(self.per_class, name))

    def cap_range(self, name: str) -> tuple[float, float]:
        """The smallest and the largest cap of this class."""
        low, high = self._lookup(self.cap_ranges, name)
        return float(low), float(high)

    def points_before(self, name: str, block: int) -> int:
        """How many points of the class's sequence the blocks before `block` use."""
        return int(self._lookup(self.used, name, 0)) + (block - self.first_block) * self.count(name)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Plan:
        """Read a plan from JSON data; what is missing keeps its default."""
        unknown = sorted(set(data) - {f.name for f in fields(cls)})
        if unknown:
            raise SpecError(f"unknown plan field(s) {unknown}; valid: {[f.name for f in fields(cls)]}")
        out = dict(data)
        if "classes" in out:
            out["classes"] = tuple(out["classes"])
        return cls(**out)


# ---------------------------------------------------------------- the sequence
def _number(*label: object) -> int:
    """A reproducible random whole number below 2^64 for a label."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, label)).encode()).digest()[:8], "big")


def _direction_numbers(dimension: int) -> list[int]:
    degree, coefficients, first = _SOBOL_PARAMETERS[dimension]
    if degree == 0:
        return [1 << (_BITS - 1 - k) for k in range(_BITS)]
    m = list(first)
    for k in range(degree, _BITS):
        value = m[k - degree] ^ (m[k - degree] << degree)
        for j in range(1, degree):
            if coefficients >> (degree - 1 - j) & 1:
                value ^= m[k - j] << j
        m.append(value)
    return [m[k] << (_BITS - 1 - k) for k in range(_BITS)]


_DIRECTIONS = tuple(_direction_numbers(d) for d in range(len(_SOBOL_PARAMETERS)))


def sobol(index: int, dimension: int, scramble: str | None = None) -> float:
    """Coordinate of point `index` of the Sobol sequence, in (0, 1).

    Every group of 2^k points that starts at a multiple of 2^k is evenly spread. With
    `scramble`, any text, the digits are flipped at random, each depending on the ones
    before it (Owen's scrambling). That moves the points and keeps the spread.
    """
    bits = 0
    for k, direction in enumerate(_DIRECTIONS[dimension]):
        if index >> k & 1:
            bits ^= direction
    if scramble is not None:
        flips = [_number(scramble, dimension, k, bits >> (_BITS - k)) & 1 for k in range(_BITS)]
        bits ^= sum(flip << (_BITS - 1 - k) for k, flip in enumerate(flips))
    return (bits + 0.5) / 2**_BITS


# ---------------------------------------------------------------- one block
def request_seed(caps: Mapping[str, float]) -> int:
    """The seed of a random start, from 1 to 99999999, derived from the request."""
    return 1 + _number("seed", json.dumps(dict(caps), sort_keys=True)) % _MAX_SEED


def _random_starts(plan: Plan, name: str, block: int) -> set[int]:
    """Which points of a class in a block start from a random design."""
    if not plan.random_starts:
        return set()
    label = f"{plan.master_seed}|{name}"
    first, count = plan.points_before(name, block), plan.count(name)
    points = range(first, first + count)
    if plan.balanced_starts:
        # Which points is drawn: a plain alternation would follow the caps, because
        # every second point lies in the upper half of a range. For the same reason the
        # blocks take turns by the parity of their binary digits.
        turn = (block - plan.first_block).bit_count() + _number(label, "start")
        extra = count % 2 and turn % 2
        return set(sorted(points, key=lambda index: _number(label, "start", index))[: count // 2 + extra])
    # The parity of the binary digits alternates between the two starts without
    # following any of the caps. For sets, the last digit is left out: the top half
    # of every cap depends on it.
    shift = 0 if "-" not in name else 1
    return {index for index in points if ((index >> shift).bit_count() + _number(label, "start")) % 2}


def _requests(plan: Plan, name: str, block: int) -> Iterator[SampleSpec]:
    """The requests of one class in one block."""
    motions = name.split("-")
    low, high = plan.cap_range(name)
    label = f"{plan.master_seed}|{name}"
    first = plan.points_before(name, block)
    random_starts = _random_starts(plan, name, block)
    for index in range(first, first + plan.count(name)):
        # Four digits are enough for a cap and keep the files readable.
        caps = {m: float(f"{low * (high / low) ** sobol(index, d, label):.4g}") for d, m in enumerate(motions)}
        start: dict[str, Any] = {"initial_design": "random", "seed": request_seed(caps)} if index in random_starts else {}
        yield SampleSpec(f"b{block:03d}-{name}-{index + 1:03d}", caps, block=block, **start)


def _repeated(plan: Plan, requests: Sequence[SampleSpec]) -> list[SampleSpec]:
    """The requests of a block that it has twice."""
    waiting = sorted(requests, key=lambda spec: _number(plan.master_seed, "repeat", spec.sample_id))
    drawn: list[SampleSpec] = []
    for group, number in plan.repeats_from.items():
        members = [spec for spec in waiting if REPEAT_GROUPS[group](spec)][:number]
        if len(members) < number:
            raise SpecError(f"the block has only {len(members)} request(s) of the group {group} to repeat, not {number}")
        drawn += members
        waiting = [spec for spec in waiting if spec not in members]
    return drawn + waiting[: plan.repeats - len(drawn)]


def draw_block(block: int, plan: Plan | None = None) -> Batch:
    """The batch of one block.

    Sample ids are b<block>-<class>-<number>, where the number counts the requests
    of the class over all blocks. A repeat has the id of its request and "-rep".
    """
    plan = plan or Plan()
    if block < plan.first_block:
        raise SpecError(f"the plan starts at block {plan.first_block}, got block {block}")
    requests = [spec for name in plan.classes for spec in _requests(plan, name, block)]
    drawn = _repeated(plan, requests)
    repeats = [
        SampleSpec(f"{spec.sample_id}-rep", spec.caps, initial_design=spec.initial_design, seed=spec.seed, block=block)
        for spec in requests
        if spec in drawn
    ]
    return Batch(
        f"block{block:03d}",
        (*requests, *repeats),
        max_running=plan.max_running,
        log_linear_solves=plan.log_linear_solves,
    )


def batch_text(batch: Batch) -> str:
    """The batch file: the job settings that differ from their defaults, then one line per sample."""
    settings = {
        f.name: getattr(batch, f.name) for f in fields(Batch) if f.name != "samples" and getattr(batch, f.name) != f.default
    }
    lines = [f"  {json.dumps(name)}: {json.dumps(value)}," for name, value in settings.items()]
    samples = ",\n".join("    " + json.dumps(spec.to_dict()) for spec in batch.samples)
    return "\n".join(["{", *lines, '  "samples": [', samples, "  ]", "}"]) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; see the module text."""
    parser = argparse.ArgumentParser(prog="python3 -m dataset.sampler", description="Write the batch files of blocks.")
    parser.add_argument("blocks", nargs="+", type=int, metavar="BLOCK", help="number of a block, 1 for the first")
    parser.add_argument("--plan", type=Path, help="JSON file with the plan fields that differ from the defaults")
    parser.add_argument("--out-dir", type=Path, required=True, help="existing folder for block<NNN>.json")
    args = parser.parse_args(argv)
    try:
        plan = Plan.from_dict(json.loads(args.plan.read_text(encoding="utf-8"))) if args.plan else Plan()
        for block in args.blocks:
            batch = draw_block(block, plan)
            path = args.out_dir / f"{batch.batch}.json"
            path.write_text(batch_text(batch), encoding="utf-8", newline="\n")
            sizes = Counter(len(spec.caps) for spec in batch.samples)
            print(f"{path}: {len(batch.samples)} samples, compliant motions: {dict(sorted(sizes.items()))}")
    except (SpecError, OSError, ValueError, TypeError) as exc:
        print(f"sampler: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
