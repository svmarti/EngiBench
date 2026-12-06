# Flexure 3D v0

Three-dimensional flexures (compliant mechanisms in one piece) from topology optimisation, each with its simulated stiffness in six motions. The dataset belongs to the problem `Flexure3D` of [EngiBench](https://github.com/IDEALLab/EngiBench). It is meant for inverse design: given six stiffnesses, find a design that has them.

**Status: {{STATUS}}** When rows are added, rows can move between the splits, so name the revision of the Hub you used when you report results.

**Licence:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), as for all EngiBench datasets. You may use and change the data for non-commercial purposes if you name the source and share your version under the same licence.

```python
from datasets import load_dataset
import numpy as np

dataset = load_dataset("{{REPO_ID}}")
row = dataset["train"][0]
design = np.array(row["optimal_design"], dtype=np.float32)  # (32, 32, 32), only 0 and 1
alpha = [row[f"alpha_{m}"] for m in ("tx", "ty", "tz", "rx", "ry", "rz")]
```

## The problem

A cube of 40 mm is divided into 32 x 32 x 32 elements. Its bottom face is fixed. Its top face is moved as a rigid body, in one of six ways: by {{TRANSLATION}} mm along x, y or z (`tx`, `ty`, `tz`), or by {{ROTATION}} rad about the same axes through the centre of the cube (`rx`, `ry`, `rz`). The material is linear elastic with the properties of a soft filament (FibreFlex 40D), and the strains are small.

**`alpha`** of a motion is the strain energy of the design divided by that of the solid cube under the same motion. In this linear setting it is the ratio of the stiffnesses: 1 is as stiff as the solid cube, 0.1 is ten times softer.

**The responses hold for small strokes.** They were computed at the strokes above, but in a linear model an alpha does not depend on the stroke. A real flexure that is bent far is stiffer or softer than that, and it can behave differently in `+x` and `-x`. The dataset says nothing about this.

Every design comes from an optimisation that keeps the alphas of one to five *compliant* motions below given caps and makes the other motions as stiff as possible. Sets of compliant motions that differ only by exchanging x and y are one class. This version has designs of {{N_CLASSES}} of the 38 classes. The caps are spread evenly on a logarithmic scale, independently for every motion: from 0.02 to 0.30 for a single compliant motion and from 0.05 to 0.30 for sets. (The pilot also has 0.40 for single motions.)

## A row

**Axis order: axis 0 is z (from the fixed to the moved face), axis 1 is y, axis 2 is x.**

| Column | Meaning |
| --- | --- |
| `optimal_design` | The **discrete design**: only 0 (empty) and 1 (solid). It is the continuous design, thresholded at a density of 0.5; contacts along edges and corners are filled, and parts without a connection between the two faces are removed. |
| `alpha_tx` ... `alpha_rz` | The response of `optimal_design`, solved as it is. These are the conditions of the EngiBench problem. |
| `optimal_design_continuous` | The density from the optimiser, between 0 and 1. |
| `alpha_continuous_*` | The response of `optimal_design_continuous`. |
| `alpha_export_*` | The response of the discrete design as the optimisation code reports it. There, empty cells have the density 0.001 instead of 0, which makes compliant motions about {{EXPORT_EFFECT}} stiffer (median). Do not mix it with `alpha_*`. |
| `compliant_class`, `n_compliant` | The class of the compliant motions, for example `tx-ry`, and their number. Sets that differ only by exchanging x and y have the same class. |
| `compliant_*`, `cap_*` | What the optimiser was asked for. The caps are limits, not targets: use `alpha_*` as the label. |
| `initial_design`, `seed` | The optimiser started from a solid cube or from a random density. |
| `request_id` | The same for rows that answer the same request. |
| `sample_id`, `block` | Name of the sample, and the production block (empty for the pilot). |
| `cycles_done`, `cycles_requested`, `stop_reason` | Whether the optimisation finished. |
| `gate_ok`, `gate_failed_checks` | Whether the discrete design passes the print check, and what it fails. |
| `evaluation_complete`, `discrete_solve_complete`, `history_check_ok` | Whether all responses could be computed, and whether the evaluation reproduced the last cycle of the optimisation. |
| `alpha_max_rel_diff` | The largest relative change of an alpha by thresholding. |
| `symmetry_mirror_x`, `_y`, `_z`, `symmetry_swap_xy` | Correlation of the continuous design with its image; 1 for a symmetric design. |
| `solid_fraction_discrete`, `grey_fraction` | Share of solid cells in the discrete design, and of cells between 0.2 and 0.8 in the continuous one. |
| `load_reductions`, `rescue_attempts` | Interventions of the optimiser after a failed solve. |
| `flexure_to_version`, `flexure_to_commit`, `engibench_commit`, `firedrake_version`, `ranks`, `node_cpu`, `cpu_hours`, `timestamp_utc` | Where the row comes from. |

## Splits

- **`train`, `val` and `test`** hold the rows whose optimisation finished, whose responses are complete and whose design passes the print check.
- **`flagged`** holds all other rows. They are valid pairs of design and response, but the designs are unfinished or nearly solid. Leave them out of training and evaluation. Where an optimisation stopped early, the request was usually run again; the finished row has the same `request_id` and is in another split.
- **Rows with the same compliant motions and caps are always in the same split,** whatever their starting design. Flagged rows are the only exception.

Rows per class of compliant motions:

{{CLASSES}}

## Symmetry

The problem does not change when the cube is mirrored or when x and y are exchanged. Every design therefore has up to 16 images whose response is known without a solve:

| Image | Design (NumPy) | Response |
| --- | --- | --- |
| Mirrored in x, y or z | `design[:, :, ::-1]`, `design[:, ::-1]`, `design[::-1]` | unchanged |
| x and y exchanged | `design.transpose(0, 2, 1)` | `tx` and `ty` change places, and so do `rx` and `ry` |

Eight images were solved as a check: every alpha agreed with the prediction within 1e-5. The images are **not** in the dataset. Generate them for training, and keep all images of a design in one split.

## How exact are the labels?

- **Simulating a stored design again** gives the stored alphas, up to the tolerance of the solver.
- **Different designs can have the same response.** Judge a generated design by simulating it, not by comparing its cells with a design of the dataset.
- **Asking the optimiser for the same design again** gives a slightly different one. Two runs of the same request differ by rounding errors, which grow from cycle to cycle, most of all in the second half, when the design is sharpened towards 0 and 1. In most requests the alphas of two runs then differ by about 1 %.
- **Thin parts make the difference much larger.** Where a few cells decide whether a connection survives the thresholding, the discrete designs of two runs can differ by tens of percent in an alpha, while their continuous designs differ by a few percent. The column `alpha_max_rel_diff` marks these designs. In {{THIN_SHARE}} of all designs, thresholding changes an alpha by more than 20 %.
- **This is the noise of the optimiser, not of the labels.** Every label belongs to the design in its own row. But a model cannot be expected to hit the target of such a design more closely than the optimiser repeats it.

Some requests were run more than once to measure this. For each of them, the table takes the alpha that differs most between the finished runs:

{{REPEATS}}

## How it was made

| | |
| --- | --- |
| Optimiser and solver | flexure_to {{FLEXURE_TO}}, on Firedrake {{FIREDRAKE}} |
| Scripts | [EngiBench fork](https://github.com/svmarti/EngiBench), commit {{ENGIBENCH_COMMIT}} |
| Optimisation | {{CYCLES}} cycles of the method of moving asymptotes, density filter of 4 mm, projection from cycle 41 on |
| Linear solver | stops after 1,000 iterations; after 300 in the pilot and in block 1, where some runs stopped early because of it. A run that finished is not affected by the limit |
| Elements | eight-node bricks with a constant pressure per element |
| Runs | {{RANKS}} MPI processes each, {{CPU_HOURS}} CPU-hours in total, on the Euler cluster of ETH Zurich |
