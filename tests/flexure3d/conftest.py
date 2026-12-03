"""Fixtures for the tests of the dataset scripts in `tools/flexure3d`.

`data/a1` is one small finished run (n = 16, 80 cycles, compliant `tz`, five load
increments per motion), reduced to the files and values the row code reads. Its
discrete design was never solved as a plain 0/1 field; the tests that need such a
solve invent the result (`plain` in `test_assemble_row.py`).

A few tests compare with flexure_to itself. They need a clone of TO_fixtures,
named by the environment variable `FLEXURE_TO_FIXTURES_DIR`, and are skipped
without it. Firedrake is not needed.
"""

import os
from pathlib import Path
import shutil

import pytest

from tools.flexure3d.dataset.sample_spec import SampleSpec

DATA = Path(__file__).parent / "data" / "a1"


@pytest.fixture
def spec() -> SampleSpec:
    """The request that the fixture's run answers."""
    overrides = {"solver.ramp_dt0": 0.125, "solver.ramp_dt_max": 0.25, "solver.linear_max_it": 300}
    return SampleSpec("A1", {"tz": 0.05}, n=16, ranks=8, overrides=overrides)


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    """A copy of the finished sample folder that a test may change."""
    folder = tmp_path / "A1"
    shutil.copytree(DATA, folder)
    # The row code only asks whether this file exists.
    (folder / "run" / "to_final.npz").touch()
    return folder


@pytest.fixture
def to_fixtures() -> Path:
    """The TO_fixtures clone; skips the test if there is none."""
    path = os.environ.get("FLEXURE_TO_FIXTURES_DIR")
    if not path or not (Path(path) / "flexure_to" / "cli.py").is_file():
        pytest.skip("FLEXURE_TO_FIXTURES_DIR does not name a clone of TO_fixtures")
    for module in ("yaml", "scipy"):
        pytest.importorskip(module)
    return Path(path)
