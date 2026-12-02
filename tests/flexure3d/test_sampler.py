from collections import Counter
import itertools
import json
import math
from pathlib import Path

import pytest

from engibench.problems.flexure3d.model.settings import MOTIONS
from tools.flexure3d.dataset import sampler
from tools.flexure3d.dataset.sample_spec import class_name
from tools.flexure3d.dataset.sample_spec import load_batch
from tools.flexure3d.dataset.sample_spec import SampleSpec
from tools.flexure3d.dataset.sample_spec import SpecError
from tools.flexure3d.dataset.sampler import batch_text
from tools.flexure3d.dataset.sampler import draw_block
from tools.flexure3d.dataset.sampler import Plan
from tools.flexure3d.dataset.sampler import sobol

SPECS = Path(sampler.__file__).parents[1] / "specs"
BLOCKS = {k: draw_block(k) for k in range(1, 11)}


def requests(*blocks: int) -> list[SampleSpec]:
    return [spec for k in blocks for spec in BLOCKS[k].samples if not spec.sample_id.endswith("-rep")]


def position(spec: SampleSpec) -> list[float]:
    """The caps on the scale that runs from 0 (smallest cap of the class) to 1 (largest), logarithmically."""
    low, high = Plan().cap_range(class_name(spec.caps))
    return [math.log(cap / low) / math.log(high / low) for cap in spec.caps.values()]


# ---------------------------------------------------------------- the classes
def test_there_are_25_classes() -> None:
    classes = Plan().classes
    assert Counter(len(name.split("-")) for name in classes) == {1: 4, 2: 9, 3: 12}
    sets = [s for size in (1, 2, 3) for s in itertools.combinations(MOTIONS, size)]
    assert {class_name(s) for s in sets} == set(classes)


def test_exchanging_x_and_y_keeps_the_class() -> None:
    assert class_name(["ty"]) == class_name(["tx"]) == "tx"
    assert class_name(["rx", "ty"]) == class_name(["tx", "ry"]) == "tx-ry"
    assert class_name(["ry", "tx", "tz"]) == "tx-tz-ry"
    assert class_name(["tx", "rx"]) != class_name(["tx", "ry"])


# ---------------------------------------------------------------- one block
def test_a_block_has_the_planned_mix() -> None:
    for k, batch in BLOCKS.items():
        assert (batch.batch, batch.max_running, len(batch.samples)) == (f"block{k:03d}", 20, 100)
        counts = Counter(class_name(spec.caps) for spec in requests(k))
        assert counts == {name: 2 if len(name.split("-")) == 1 else 4 for name in Plan().classes}
        assert {spec.block for spec in batch.samples} == {k}


def test_a_repeat_is_the_same_request_under_another_name() -> None:
    for batch in BLOCKS.values():
        by_id = {spec.sample_id: spec for spec in batch.samples}
        repeats = [spec for spec in batch.samples if spec.sample_id.endswith("-rep")]
        assert len(repeats) == 8  # noqa: PLR2004
        assert all(spec.request_id == by_id[spec.sample_id.removesuffix("-rep")].request_id for spec in repeats)
    drawn = [spec.sample_id.split("-", 1)[1] for k in BLOCKS for spec in BLOCKS[k].samples if "-rep" in spec.sample_id]
    assert len(set(drawn)) == len(drawn)  # another draw in every block


def test_one_half_of_every_class_starts_from_a_random_design() -> None:
    for k in BLOCKS:
        groups: dict[str, list[bool]] = {}
        for spec in requests(k):
            groups.setdefault(class_name(spec.caps), []).append(spec.initial_design == "random")
        assert all(sum(starts) * 2 == len(starts) for starts in groups.values())
    seeds = [spec.seed for spec in requests(*BLOCKS) if spec.seed is not None]
    assert len(seeds) == len(set(seeds)) == 46 * len(BLOCKS)


def test_the_seed_follows_from_the_request() -> None:
    assert sampler.request_seed({"tx": 0.1, "rz": 0.2}) == sampler.request_seed({"rz": 0.2, "tx": 0.1})
    assert sampler.request_seed({"tx": 0.1, "rz": 0.2}) != sampler.request_seed({"tx": 0.1, "rz": 0.3})


# ---------------------------------------------------------------- the caps
def test_the_caps_stay_in_their_ranges() -> None:
    for spec in requests(*BLOCKS):
        low = 0.02 if len(spec.caps) == 1 else 0.05
        assert all(low <= cap <= 0.30 for cap in spec.caps.values())  # noqa: PLR2004


def test_the_points_of_a_class_divide_every_cap_range_evenly() -> None:
    """One cap in each half (singles) or quarter (sets) of the range, in every block."""
    for k in BLOCKS:
        groups: dict[str, list[list[float]]] = {}
        for spec in requests(k):
            groups.setdefault(class_name(spec.caps), []).append(position(spec))
        for points in groups.values():
            for values in zip(*points, strict=True):
                assert sorted(int(v * len(points)) for v in values) == list(range(len(points)))


def test_no_request_comes_twice() -> None:
    caps = [tuple(spec.caps.items()) for spec in requests(*BLOCKS)]
    assert len(set(caps)) == len(caps)
    ids = [spec.sample_id for batch in BLOCKS.values() for spec in batch.samples]
    assert len(set(ids)) == len(ids)


def test_the_blocks_together_fill_the_cap_space() -> None:
    """After eight blocks (32 points), every class has a point in each eighth of the space of its first three caps."""
    groups: dict[str, set[tuple[int, ...]]] = {}
    for spec in requests(*range(1, 9)):
        groups.setdefault(class_name(spec.caps), set()).add(tuple(int(2 * v) for v in position(spec)))
    assert all(len(cells) == 2 ** len(name.split("-")) for name, cells in groups.items())


def test_the_sequence_is_the_one_of_scipy() -> None:
    qmc = pytest.importorskip("scipy.stats.qmc")
    ours = sorted(tuple(sobol(i, d) - 0.5 / 2**32 for d in range(5)) for i in range(256))
    theirs = sorted(map(tuple, qmc.Sobol(5, scramble=False, bits=32).random(256)))
    assert ours == theirs


# ---------------------------------------------------------------- reproducible
def test_a_block_does_not_depend_on_the_ones_before() -> None:
    assert draw_block(7) == BLOCKS[7]
    assert draw_block(7, Plan(master_seed=1)) != BLOCKS[7]


def test_the_committed_files_are_the_blocks_of_the_plan() -> None:
    files = sorted(SPECS.glob("block*.json"))
    assert files
    for path in files:
        batch = load_batch(path)
        (block,) = {spec.block for spec in batch.samples}
        assert block is not None
        assert path.read_text(encoding="utf-8") == batch_text(draw_block(block))


# ---------------------------------------------------------------- another plan
def test_a_changed_plan_continues_where_the_first_one_stopped() -> None:
    plan = Plan.from_dict(
        {
            "first_block": 2,
            "used": {"1": 2, "2": 4, "3": 4},
            "per_class": {"1": 1, "2": 2, "3": 4, "tx-ty-tz": 0},
            "repeats": 0,
        }
    )
    batch = draw_block(2, plan)
    counts = Counter(class_name(spec.caps) for spec in batch.samples)
    assert (counts["tx"], counts["tx-ry"], counts["rx-ry-rz"], counts["tx-ty-tz"]) == (1, 2, 4, 0)
    # The same points as in the first plan's block 2, as far as there are some.
    assert {tuple(s.caps.items()) for s in batch.samples} < {tuple(s.caps.items()) for s in requests(2)}
    with pytest.raises(SpecError, match="starts at block 2"):
        draw_block(1, plan)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"classes": ["ty"]}, "not the name of a class"),
        ({"classes": ["tx", "tx"]}, "different names"),
        ({"per_class": {"1": 2}}, "no entry"),
        ({"cap_ranges": {"1": [0.3, 0.02], "2": [0.05, 0.3], "3": [0.05, 0.3]}}, "cap range"),
        ({"repeats": 93}, "repeats"),
        ({"cap_range": {}}, "unknown plan field"),
    ],
)
def test_bad_plans_are_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        Plan.from_dict(changes)


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"classes": ["tx", "tz-rx"], "repeats": 1, "random_starts": False}), encoding="utf-8")
    assert sampler.main(["1", "3", "--plan", str(plan), "--out-dir", str(tmp_path)]) == 0
    batch = load_batch(tmp_path / "block003.json")
    assert [spec.sample_id for spec in batch.samples][:3] == ["b003-tx-005", "b003-tx-006", "b003-tz-rx-009"]
    assert len(batch.samples) == 7  # noqa: PLR2004
    assert all(spec.initial_design == "solid" for spec in batch.samples)
    plan.write_text("{}", encoding="utf-8")
    assert sampler.main(["0", "--plan", str(plan), "--out-dir", str(tmp_path)]) == 2  # noqa: PLR2004
    assert "starts at block 1" in capsys.readouterr().err
