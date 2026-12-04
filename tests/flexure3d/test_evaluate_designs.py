"""The script that simulates a file of designs in a batch job, without a container."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.v0 import Flexure3DSimulationResult

SCRIPT = Path(__file__).parents[2] / "tools/flexure3d/evaluate/evaluate_designs.py"


@pytest.fixture
def script() -> Any:
    spec = importlib.util.spec_from_file_location("evaluate_designs", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Problem:
    """Gives every design the response `mean density` in all motions, and an empty one none."""

    def simulate_batch(self, designs: Any, targets: Any) -> list[Flexure3DSimulationResult]:
        results = []
        for design, target in zip(designs, targets, strict=True):
            value = float(design.mean()) or math.nan
            assert list(target) == [f"alpha_{m}" for m in MOTIONS]
            results.append(
                Flexure3DSimulationResult(
                    objective_values=np.array([0.5]),
                    alpha=dict.fromkeys(MOTIONS, value),
                    stiffness=dict.fromkeys(MOTIONS, value),
                    solve_complete=not math.isnan(value),
                    failure="empty" if math.isnan(value) else "",
                    solid_fraction=float(design.mean()),
                    printable=True,
                    failed_print_checks=(),
                    grey_fraction=0.0,
                    thresholded_fraction=0.0,
                    repaired_fraction=0.0,
                    flexure_to="1.5.2",
                )
            )
        return results


@pytest.mark.parametrize(("cpus", "groups"), [(range(16), 4), (range(3, 13), 4), (range(3), 4)])
def test_the_containers_do_not_share_cores(script: Any, cpus: range, groups: int) -> None:
    divided = script.core_groups(list(cpus), groups)
    assert len(divided) == groups
    assert len({len(group) for group in divided}) == 1
    used = [cpu for group in divided for cpu in group]
    assert len(used) == len(set(used))
    assert set(used) <= set(cpus)


def test_results_and_summary(script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    designs = np.stack([np.full((4, 4, 4), value, dtype=np.float16) for value in (1.0, 0.5, 0.0)])
    file = tmp_path / "designs.npz"
    np.savez(file, designs=designs, targets=np.full((3, 6), 0.3), names=np.array(["a", "b", "c"]))
    monkeypatch.setattr(script, "_problem", Problem())
    script.solve(str(file), str(tmp_path), [0, 2])
    results = script.read_results(tmp_path, 3)
    assert [None if r is None else r["name"] for r in results] == ["a", None, "c"]
    assert results[0]["target"]["alpha_tx"] == pytest.approx(0.3)
    assert results[2]["alpha"]["rz"] is None  # NaN is not JSON
    assert json.loads((tmp_path / "design-0002.json").read_text(encoding="utf-8"))["failure"] == "empty"

    known = np.full((3, 6), np.nan)
    assert not script.summary(results, known)[1]  # one result is missing
    script.solve(str(file), str(tmp_path), [1])
    results = script.read_results(tmp_path, 3)
    assert script.summary(results, known)[1]
    known[1] = 0.5
    assert script.summary(results, known)[1]
    known[0] = 1.001
    assert not script.summary(results, known)[1]  # farther from the known response than the solver allows
    known[0] = np.nan
    known[2] = 0.5
    assert not script.summary(results, known)[1]  # a design with a known response was not solved
