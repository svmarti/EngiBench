"""`Flexure3D.optimize` asks flexure_to for the same as the jobs that made the dataset."""

from pathlib import Path

import pytest

from engibench.problems.flexure3d import Flexure3D
from engibench.problems.flexure3d.model.request import optimization_settings
from engibench.problems.flexure3d.model.settings import MOTIONS
from engibench.problems.flexure3d.model.settings import run_file
from tools.flexure3d.dataset.sample_spec import load_batch

SPECS = Path(__file__).parents[2] / "tools" / "flexure3d" / "specs"


@pytest.mark.parametrize("batch", ["t03", "block001", "block002"])
def test_a_row_of_the_dataset_leads_to_the_run_file_of_its_job(batch: str) -> None:
    for spec in load_batch(SPECS / f"{batch}.json").samples:
        row = {
            "optimal_design": [None] * spec.n,
            **{f"alpha_{m}": 0.5 for m in MOTIONS},
            **{f"compliant_{m}": m in spec.caps for m in MOTIONS},
            **{f"cap_{m}": spec.caps.get(m) for m in MOTIONS},
            "cycles_requested": spec.cycles,
            "initial_design": spec.initial_design,
            "seed": spec.seed,
            "ranks": spec.ranks,
        }
        config = Flexure3D(**Flexure3D.config_of_row(row)).config
        settings = optimization_settings(
            config.n,
            {m: getattr(config, f"alpha_{m}") for m in config.compliant},
            n_cycles=config.n_cycles,
            initial_design=config.initial_design,
            seed=config.seed,
        )
        assert run_file(settings, "") == run_file(spec.run_settings(), ""), spec.sample_id
