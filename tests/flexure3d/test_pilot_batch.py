from pathlib import Path

from engibench.problems.flexure3d.model.settings import TRANSFORMS
from tools.flexure3d.dataset import sample_spec
from tools.flexure3d.dataset.sample_spec import load_batch

BATCH = load_batch(Path(sample_spec.__file__).parents[1] / "specs" / "t03.json")


def test_forty_samples_at_the_production_settings() -> None:
    assert (len(BATCH.samples), BATCH.max_running, BATCH.mem_per_rank, BATCH.time_limit) == (40, 20, "3G", "04:00:00")
    assert {(s.n, s.ranks, s.cycles, s.regime, s.cutoff) for s in BATCH.samples} == {(32, 16, 80, "linear", 0.5)}
    assert not any(s.overrides for s in BATCH.samples)
    assert (BATCH.reevaluate, BATCH.transforms) == (("tz-c05", "rx-c10"), TRANSFORMS)


def test_the_groups_have_the_planned_sizes() -> None:
    plain = [s for s in BATCH.samples if s.seed is None and not s.note]
    singles = [s.caps for s in plain if len(s.caps) == 1]
    assert singles == [{m: c} for m in ("tx", "tz", "rx", "rz") for c in (0.02, 0.05, 0.1, 0.2, 0.4)]
    sets = [s.compliant for s in plain if len(s.caps) > 1 and set(s.caps.values()) == {0.1}]
    assert (sum(len(c) == 2 for c in sets), sum(len(c) == 3 for c in sets), len(set(sets))) == (9, 3, 12)  # noqa: PLR2004
    assert [s.caps for s in plain if len(set(s.caps.values())) > 1] == [{"tx": 0.05, "ty": 0.2}]
    assert [(s.caps, s.seed) for s in BATCH.samples if s.seed is not None] == [
        ({"tz": 0.05}, 1),
        ({"tz": 0.05}, 2),
        ({"rx": 0.1}, 1),
        ({"rx": 0.1}, 2),
    ]


def test_only_the_planned_samples_repeat_a_request() -> None:
    groups: dict[str, list[str]] = {}
    for spec in BATCH.samples:
        groups.setdefault(spec.request_id, []).append(spec.sample_id)
    repeated = [ids for ids in groups.values() if len(ids) > 1]
    assert repeated == [["tz-c05", "tz-c05-rep2"], ["rx-c10", "rx-c10-rep2", "rx-c10-rep3"]]


def test_the_names_state_the_caps() -> None:
    for spec in BATCH.samples:
        parts = [f"{m}-c{100 * c:02.0f}" for m, c in spec.caps.items()]
        if len(set(spec.caps.values())) == 1:  # one cap for all motions is written once
            parts = [*spec.compliant, parts[0].split("-")[1]]
        assert spec.sample_id.split("-rep")[0].split("-rnd")[0] == "-".join(parts)
