# Flexure3D

Design a flexure, a compliant mechanism in one piece, that has a given stiffness in each of
six motions. The problem, its conditions, the dataset and the limits are described on the
[documentation page](../../../docs/problems/flexure3d.md). This file is about the package.

## Requirements

- A container runtime that EngiBench supports (Docker, Podman or Apptainer). The image is
  the stock `firedrakeproject/firedrake:2026.4.2`, about 2.7 GB to download.
- scipy: `pip install "engibench[flexure3d]"`.
- At least 4 cores for the default of 4 MPI ranks. With fewer, pass a smaller `ranks`, for example
  `problem.simulate_verbose(design, {**target, "ranks": 2})`: Open MPI in the container does not start
  more ranks than there are cores. The response does not depend on the number of ranks within 1e-4.

Loading the dataset, drawing a random design, thresholding and rendering need no container.

`flexure_to`, the Firedrake code that simulates and optimises, is part of the package
(`vendor/`, see [SOURCE.md](vendor/SOURCE.md)). To work with another version of it, set the
environment variable `FLEXURE_TO_FIXTURES_DIR` to a clone of `IDEALLab/TO_fixtures`. Every result
says in `flexure_to` which version was used, and whether it was the copy.

## Usage

```python
from engibench.problems.flexure3d import Flexure3D

problem = Flexure3D(seed=0)
design, index = problem.random_design()
row = problem.dataset["train"][index]
target = {key: row[key] for key in problem.conditions_keys}

result = problem.simulate_verbose(design, target)  # one design
results = problem.simulate_batch([design] * 3, targets=[target] * 3)  # many designs, one container
best, history = problem.optimize(config=problem.config_of_row(row))  # about 8 CPU-hours
```

The stored response of a design is the target here, so the objective of the simulation is
zero up to the tolerance of the solver.

A design that cannot be solved, for example an empty one, gives a result with
`solve_complete=False` and the largest objective that is possible for its target. An
exception means that the solver could not be used at all: no container runtime, or a container
that does not start.

## Time and files

- With `n` = 32, a design in a batch of 20 took 16 s with the default of 4 ranks and 9 s with 16,
  everything included (AMD EPYC 7763). A single call took 25 s with 16 ranks, most of it for the
  start of the container and of Firedrake.
- All processes together need about 4 GB with 4 ranks and 9 GB with 16. It does not grow with the
  number of designs in a batch.
- The first call also solves the solid cube, to check the reference energies (below), and compiles
  Firedrake's kernels, which takes about half a minute. The kernels are kept in a temporary folder
  as long as the `Flexure3D` object lives, so use one object for all calls. Another
  number of `ranks` compiles its own, and so does the first call after one that was stopped.
- An optimisation writes about 150 MB into the temporary folder and deletes it at the end.
- Solving one design has a limit of 30 minutes, an optimisation one of 12 hours.
  `Flexure3D(runner=FlexureRunner(CONTAINER_IMAGE, timeout=..., optimization_timeout=...))`
  changes them, and `keep_files=True` keeps the files of every call.
- `alpha` refers to the strain energies of the solid cube. They are shipped for `n` = 16, 24
  and 32. For another `n` they are solved once and kept in `~/.cache/engibench/flexure3d`.

## Tests

`tests/test_flexure3d.py` needs no container. `pytest -m slow tests/test_flexure3d.py` also tests
all rows of the dataset, and that the reference value of the shared `simulate` test belongs to them.

That value and the numbers on the documentation page have to change with every new version of the
dataset. The tools that made the dataset do both with one command (`after_upload`). They are not part
of EngiBench; they are kept, with instructions for extending the dataset, at the tag
[`flexure3d-dataset-v0`](https://github.com/svmarti/EngiBench/tree/flexure3d-dataset-v0/tools/flexure3d)
of the fork `svmarti/EngiBench`.

## Layout

| File | Content |
| --- | --- |
| `v0.py` | The problem class |
| `model/settings.py` | The physical setup, as settings of flexure_to. Standard library only |
| `model/request.py` | What an optimisation is asked for, also from a row of the dataset |
| `model/runner.py` | Solves and optimisations in the container |
| `model/solve_designs.py` | The script that solves a list of designs inside the container |
| `model/discrete.py` | Thresholding, repair and print check |
| `model/symmetry.py` | Mirrored and swapped designs and their responses |
| `model/reference_energies.json` | Strain energies of the solid cube |
| `model/source.py` | Where flexure_to comes from |
| `vendor/` | The unchanged copy of flexure_to with its licences |
