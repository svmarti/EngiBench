from collections import Counter
import hashlib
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
from tools.flexure3d.dataset.sampler import all_classes
from tools.flexure3d.dataset.sampler import batch_text
from tools.flexure3d.dataset.sampler import draw_block
from tools.flexure3d.dataset.sampler import Plan
from tools.flexure3d.dataset.sampler import REPEAT_GROUPS
from tools.flexure3d.dataset.sampler import sobol

SPECS = Path(sampler.__file__).parents[1] / "specs"
PLAN = Plan.from_dict(json.loads((SPECS / "plans" / "from_block002.json").read_text(encoding="utf-8")))
"""The plan from block 2 on; block 1 has the defaults."""
LATER = range(2, 11)
BLOCKS = {1: draw_block(1), **{k: draw_block(k, PLAN) for k in LATER}}


def requests(*blocks: int) -> list[SampleSpec]:
    return [spec for k in blocks for spec in BLOCKS[k].samples if not spec.sample_id.endswith("-rep")]


def by_class(*blocks: int) -> dict[str, list[SampleSpec]]:
    groups: dict[str, list[SampleSpec]] = {}
    for spec in requests(*blocks):
        groups.setdefault(class_name(spec.caps), []).append(spec)
    return groups


def position(spec: SampleSpec) -> list[float]:
    """The caps on the scale that runs from 0 (smallest cap of the class) to 1 (largest), logarithmically."""
    low, high = PLAN.cap_range(class_name(spec.caps))
    return [math.log(cap / low) / math.log(high / low) for cap in spec.caps.values()]


# ---------------------------------------------------------------- the classes
def test_there_are_38_classes_and_block_1_has_the_first_25() -> None:
    assert PLAN.classes == all_classes(5)
    assert Counter(len(name.split("-")) for name in PLAN.classes) == {1: 4, 2: 9, 3: 12, 4: 9, 5: 4}
    assert Plan().classes == PLAN.classes[:25]


def test_a_class_stands_for_its_sets() -> None:
    """Every set of one to five motions is in exactly one class, together with its swap."""
    swap = str.maketrans("xy", "yx")
    for size in range(1, 6):
        for motions in itertools.combinations(MOTIONS, size):
            swapped = [m.translate(swap) for m in motions]
            (name,) = (name for name in PLAN.classes if set(name.split("-")) in (set(motions), set(swapped)))
            assert class_name(motions) == class_name(swapped) == name


def test_exchanging_x_and_y_keeps_the_class() -> None:
    assert class_name(["ty"]) == class_name(["tx"]) == "tx"
    assert class_name(["rx", "ty"]) == class_name(["tx", "ry"]) == "tx-ry"
    assert class_name(["ry", "tx", "tz"]) == "tx-tz-ry"
    assert class_name(["tx", "rx"]) != class_name(["tx", "ry"])


# ---------------------------------------------------------------- one block
def test_a_block_has_the_planned_mix() -> None:
    for k, batch in BLOCKS.items():
        assert (batch.batch, batch.max_running, len(batch.samples)) == (f"block{k:03d}", 20, 100)
        plan, mix = (Plan(), (2, 4, 4)) if k == 1 else (PLAN, (1, 2, 3, 3, 2))
        counts = Counter(class_name(spec.caps) for spec in requests(k))
        assert counts == {name: mix[len(name.split("-")) - 1] for name in plan.classes}
        assert {spec.block for spec in batch.samples} == {k}
        assert batch.log_linear_solves == (k > 1)


def test_a_repeat_is_the_same_request_under_another_name() -> None:
    for batch in BLOCKS.values():
        by_id = {spec.sample_id: spec for spec in batch.samples}
        repeats = [spec for spec in batch.samples if spec.sample_id.endswith("-rep")]
        assert len(repeats) == (8 if batch.batch == "block001" else 7)
        assert all(spec.request_id == by_id[spec.sample_id.removesuffix("-rep")].request_id for spec in repeats)
    drawn = [spec.sample_id.split("-", 1)[1] for k in BLOCKS for spec in BLOCKS[k].samples if "-rep" in spec.sample_id]
    assert len(set(drawn)) == len(drawn)  # another draw in every block


def test_the_later_blocks_repeat_what_repeats_worst() -> None:
    for k in LATER:
        repeats = [spec for spec in BLOCKS[k].samples if spec.sample_id.endswith("-rep")]
        assert sum(spec.initial_design == "solid" and "tz" in spec.caps for spec in repeats) >= 3  # noqa: PLR2004
        assert sum(len(spec.caps) >= 4 for spec in repeats) >= 2  # noqa: PLR2004
        assert all(any(member(spec) for spec in repeats) for member in REPEAT_GROUPS.values())


def test_one_half_of_every_class_starts_from_a_random_design() -> None:
    for k in BLOCKS:
        for specs in by_class(k).values():
            assert abs(2 * sum(spec.initial_design == "random" for spec in specs) - len(specs)) == len(specs) % 2
    for specs in by_class(*LATER).values():
        assert abs(2 * sum(spec.initial_design == "random" for spec in specs) - len(specs)) <= 1
    seeds = [spec.seed for spec in requests(*BLOCKS) if spec.seed is not None]
    assert len(seeds) == len(set(seeds))


def test_the_start_does_not_follow_the_caps() -> None:
    """On average over the classes, the caps of the random starts are neither lower nor higher."""
    shifts: dict[int, list[float]] = {}
    for specs in by_class(*LATER).values():
        means = {}
        for start in ("solid", "random"):
            points = [position(spec) for spec in specs if spec.initial_design == start]
            means[start] = [sum(values) / len(values) for values in zip(*points, strict=True)]
        shifts.setdefault(len(specs[0].caps), []).extend(
            r - s for s, r in zip(means["solid"], means["random"], strict=True)
        )
    assert all(abs(sum(values) / len(values)) < 0.05 for values in shifts.values())  # noqa: PLR2004


def test_the_seed_follows_from_the_request() -> None:
    assert sampler.request_seed({"tx": 0.1, "rz": 0.2}) == sampler.request_seed({"rz": 0.2, "tx": 0.1})
    assert sampler.request_seed({"tx": 0.1, "rz": 0.2}) != sampler.request_seed({"tx": 0.1, "rz": 0.3})


# ---------------------------------------------------------------- the caps
def test_the_caps_stay_in_their_ranges() -> None:
    for spec in requests(*BLOCKS):
        low = 0.02 if len(spec.caps) == 1 else 0.05
        assert all(low <= cap <= 0.30 for cap in spec.caps.values())  # noqa: PLR2004


def test_the_points_of_a_class_divide_every_cap_range_evenly() -> None:
    """One cap in each part of the range, for every group of 2, 4, 8 points that starts at a multiple of its size."""
    for specs in by_class(*BLOCKS).values():
        points = [position(spec) for spec in specs]
        for size in (2, 4, 8):
            for first in range(0, len(points) - size + 1, size):
                for values in zip(*points[first : first + size], strict=True):
                    assert sorted(int(v * size) for v in values) == list(range(size))


def test_no_request_comes_twice() -> None:
    caps = [tuple(spec.caps.items()) for spec in requests(*BLOCKS)]
    assert len(set(caps)) == len(caps)
    ids = [spec.sample_id for batch in BLOCKS.values() for spec in batch.samples]
    assert len(set(ids)) == len(ids)


def test_the_new_plan_continues_the_sequences_of_block_1() -> None:
    for name, specs in by_class(*BLOCKS).items():
        assert [spec.sample_id.split("-", 1)[1] for spec in specs] == [f"{name}-{k:03d}" for k in range(1, len(specs) + 1)]
    with pytest.raises(SpecError, match="starts at block 2"):
        draw_block(1, PLAN)


def test_the_blocks_together_fill_the_cap_space() -> None:
    """After ten blocks, every class has a combination of low and high caps for almost every way to choose them."""
    for name, specs in by_class(*BLOCKS).items():
        combinations = {tuple(int(2 * v) for v in position(spec)) for spec in specs}
        assert len(combinations) >= min(0.7 * 2 ** len(name.split("-")), 0.7 * len(specs)), name


def test_the_sequence_is_the_one_of_scipy() -> None:
    qmc = pytest.importorskip("scipy.stats.qmc")
    ours = sorted(tuple(sobol(i, d) - 0.5 / 2**32 for d in range(5)) for i in range(256))
    theirs = sorted(map(tuple, qmc.Sobol(5, scramble=False, bits=32).random(256)))
    assert ours == theirs


# ---------------------------------------------------------------- reproducible
def test_a_block_does_not_depend_on_the_ones_before() -> None:
    assert draw_block(7, PLAN) == BLOCKS[7]
    assert draw_block(1) != draw_block(1, Plan(master_seed=1))


def test_block_1_is_the_one_that_ran() -> None:
    """The checksum is the one of the file that was submitted on 2 December."""
    text = batch_text(draw_block(1))
    assert text == (SPECS / "block001.json").read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode()).hexdigest() == "ead8550db0be80caf8018924d08b82c838d0444d7b8ea47bfd04de0758ed923d"


def test_the_committed_files_are_the_blocks_of_the_plan() -> None:
    files = sorted(SPECS.glob("block[0-9][0-9][0-9].json"))
    assert len(files) > 1
    for path in files:
        assert path.read_text(encoding="utf-8") == batch_text(BLOCKS[int(path.stem.removeprefix("block"))])


def test_the_reruns_are_requests_of_block_1() -> None:
    batch = load_batch(SPECS / "block001-rerun.json")
    stopped = {spec.sample_id: spec for spec in BLOCKS[1].samples}
    assert [spec.sample_id for spec in batch.samples] == [
        f"b001-{name}-rerun" for name in ("rx-rz-001", "tz-rx-rz-001", "tx-tz-rz-004")
    ]
    for spec in batch.samples:
        assert spec.request_id == stopped[spec.sample_id.removesuffix("-rerun")].request_id
        assert (spec.block, spec.run_settings()["solver.linear_max_it"]) == (1, 1000)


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
    assert {tuple(s.caps.items()) for s in batch.samples} < {tuple(s.caps.items()) for s in draw_block(2).samples}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"classes": ["ty"]}, "not the name of a class"),
        ({"classes": ["tx", "tx"]}, "different names"),
        ({"per_class": {"1": 2}}, "no entry"),
        ({"cap_ranges": {"1": [0.3, 0.02], "2": [0.05, 0.3], "3": [0.05, 0.3]}}, "cap range"),
        ({"repeats": 93}, "repeats"),
        ({"repeats_from": {"pairs": 1}}, "repeats_from"),
        ({"repeats_from": {"sets-of-4-5": 9}}, "repeats_from"),
        ({"cap_range": {}}, "unknown plan field"),
    ],
)
def test_bad_plans_are_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        Plan.from_dict(changes)


def test_a_group_must_have_enough_requests_to_repeat() -> None:
    with pytest.raises(SpecError, match="only 0 request"):
        draw_block(1, Plan(repeats_from={"sets-of-4-5": 1}))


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
