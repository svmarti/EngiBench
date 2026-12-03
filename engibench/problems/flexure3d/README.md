# Flexure3D

Design a flexure, a compliant mechanism in one piece, that has a given stiffness in each of
six motions. The problem, its conditions and its objective are described in the docstring
of `Flexure3D` in [v0.py](v0.py).

## Requirements

- A container runtime that EngiBench supports (Docker, Podman or Apptainer). The image is
  the stock `firedrakeproject/firedrake:2026.4.2`, about 2.7 GB to download.
- flexure_to, the Firedrake code that simulates and optimises. Set
  `FLEXURE_TO_FIXTURES_DIR` to a clone of `IDEALLab/TO_fixtures` at the tag `v1.5.2`.
- scipy: `pip install "engibench[flexure3d]"`.

Loading the dataset, drawing a random design and rendering need neither the container nor
flexure_to.

## Usage

```python
from engibench.problems.flexure3d import Flexure3D

problem = Flexure3D(seed=0)
design, index = problem.random_design()
target = {key: problem.dataset["train"][index][key] for key in problem.conditions_keys}
result = problem.simulate_verbose(design, target)
print(result.objective_values, result.alpha, result.printable)
```

The stored response of a design is the target here, so the objective is zero up to the
tolerance of the solver.

A design that cannot be solved, for example an empty one, gives a result with
`solve_complete=False` and the largest objective that is possible for its target. An
exception means that the solver could not be used at all: no container runtime, no
flexure_to, or a container that does not start.

## Time and files

- One call with `n` = 32 took about 70 s with the default of 4 ranks and 55 s with 16 (AMD
  EPYC 7763). Most of it is the start of the solver, so more ranks help little.
- The first solve also compiles Firedrake's kernels, about 25 s more. They are kept in a
  temporary folder as long as the `Flexure3D` object lives, so use one object for many
  designs. Another number of `ranks` compiles its own, and so does the first solve after one
  that was stopped.
- One solve has a limit of 30 minutes. `Flexure3D(runner=FlexureRunner(CONTAINER_IMAGE, timeout=...))`
  changes it.
- `alpha` refers to the strain energies of the solid cube. They are shipped for `n` = 16, 24
  and 32. For another `n` they are solved once and kept in `~/.cache/engibench/flexure3d`.

## Tests

`tests/test_flexure3d.py` needs no container. The shared test of `simulate` solves the row of
the dataset that seed 1 draws. When the dataset changes, it draws another row, and the value in
`tests/reference/simulate/problems.flexure3d.v0.Flexure3D.json` has to change with it:
`pytest -m slow tests/test_flexure3d.py` notices this without a solve.

## Layout

| File | Content |
| --- | --- |
| `v0.py` | The problem class |
| `model/settings.py` | The physical setup, as settings of flexure_to. Standard library only |
| `model/source.py` | Where flexure_to comes from |
| `model/discrete.py` | Thresholding, repair and print check |
| `model/runner.py` | One solve in the container |
| `model/symmetry.py` | Mirrored and swapped designs and their responses |
| `model/reference_energies.json` | Strain energies of the solid cube |
