# Flexure3D

``` {problem:table}
:lead: svmarti @svmarti
```

## Motivation

Flexures guide motion in precision machines, optical mounts and robots. They are one piece
of material that is soft in the motions it should allow and stiff in all others, without
friction or play. Designing one means shaping six stiffnesses at once, and a change that
softens one motion usually softens others too.

Topology optimisation can find such shapes, but every new request costs hours of computing.
Flexure3D is made for the inverse question: a generative model gets six stiffnesses and
proposes a design that has them. A check by simulation takes seconds to a minute, and the
label of a design is the same quantity that the model is asked for.

## Problem setup

The design fills a cube of 40 mm. Its bottom face is fixed (dark in the picture above). Its top face
(orange) moves as a rigid body, in one of six ways:

- `tx`, `ty`, `tz`: a translation of 2 mm along x, y or z;
- `rx`, `ry`, `rz`: a rotation of 0.1 rad about the same axes through the centre of the cube.

For each of these motions the simulator computes the strain energy `W` that the design
stores. Divided by the energy `W0` of the solid cube under the same motion, it gives the
response

$$\alpha = W / W_0 .$$

`alpha` is the stiffness relative to the solid cube: 1 is as stiff as the cube, and 0.1 is ten
times softer.

**The responses hold for small strokes.** The model is linear, in the strains and in the material
(a soft printing filament, Young's modulus 21 MPa, Poisson's ratio 0.48). An alpha
therefore does not depend on how far the top face moves. A real flexure that is bent far
becomes stiffer or softer and can behave differently in `+x` and `-x`; neither is part of this
problem.

```{figure} ../_static/img/problems/flexure3d_slices.png
:alt: Three black and white slices through a hinge, as drawn by the render method
:name: flexure3d-slices
:width: 700px
:align: center

`render()` shows the three slices through the middle of the cube. This is the hinge on the left of
the picture at the top, dataset row `rx-c10`. Its response is the default target.
```

## Design space

A design is a `float32` array of shape `(32, 32, 32)` with the density of every element, from
0 (empty) to 1 (solid). **Axis 0 is z, from the fixed to the moved face, axis 1 is y and axis 2
is x.** Another number of elements per edge can be chosen with `n`.

By default, `simulate()` solves the design that would be printed. It makes three changes:

1. Elements with a density of at least 0.5 become solid, all others empty.
2. Where two solid elements touch only along an edge or at a corner, elements are added.
3. Parts that do not connect the fixed with the moved face are removed.

With `discrete=False` the density is solved as it is. Elements with a density of 0 keep a very
small stiffness in both cases.

### Three responses in the dataset

| Columns | Response of | Use |
| --- | --- | --- |
| `alpha_*` | the discrete design `optimal_design`, with only 0 and 1 | **the label**, the conditions of this problem |
| `alpha_continuous_*` | the density `optimal_design_continuous` from the optimiser | to study the effect of the thresholding |
| `alpha_export_*` | the discrete design with a density of 0.001 in the empty elements | what the optimisation code reports for it |

The discrete response is the label because it belongs to a design that can be made. The
continuous density has grey regions that no printer can produce, and thresholding it changes the
response. The third one differs from the first because the small density adds stiffness where a design
is softest. Do not mix them.

## Objectives

0. `alpha_error`: the mean over the six motions of `|alpha - target| / target`, to be minimised.
   It is 0 for a design that has exactly the target response.

A design that cannot be solved, for example an empty one, gets the largest error that is
possible for its target, and `solve_complete=False` in the result of `simulate_verbose()`. It does
not raise an exception, so a loop over many designs does not stop.

## Conditions

```{problem:conditions}
:defaults: true
```

The conditions are the six target alphas. The defaults are the response of a hinge about x.
Not every combination can be reached, and no simple rule says which: use responses from the
dataset as targets for an evaluation. `check_constraints()` reports a target outside 0.01 to 0.98 as a
warning: the dataset covers about 0.01 to 0.98, and below 0.02 it has few designs.

## Simulator

The simulator is `flexure_to`, a [Firedrake](https://www.firedrakeproject.org) code that is part
of this package. It solves the six motions with eight-node bricks and a constant pressure per
element. It runs in the stock Firedrake container (about 2.7 GB to download) and needs one of the
container runtimes that [EngiBench supports](../utils/container.md); nothing else has to be installed
besides `pip install "engibench[flexure3d]"`.

```python
from engibench.problems.flexure3d import Flexure3D

problem = Flexure3D(seed=0)
design, index = problem.random_design()
target = {key: problem.dataset["train"][index][key] for key in problem.conditions_keys}
result = problem.simulate_verbose(design, target)
print(result.objective_values, result.alpha, result.printable)
```

**Ranks.** The solver uses 4 MPI processes by default; `ranks` changes that. On a machine with fewer than
4 cores, pass a smaller number, for example `{**target, "ranks": 2}`: Open MPI in the container does not
start more processes than there are cores. The response does not depend on the number of ranks: alphas
solved with different numbers agree within 1e-4, the rule under "How exact are the labels?" below.
The dataset was made with 16.

**Time and memory.** Measured with `n = 32` on an AMD EPYC 7763:

| | 4 ranks | 16 ranks |
| --- | ---: | ---: |
| One design in a batch of 20, everything included | 16 s | 9 s |
| A single call after the first one | not measured | 25 s |
| Memory of all processes, at most | 4 GB | 9 GB |

The first call takes about a minute, because it compiles. A design with thin parts can take several times
as long as the others.

**Many designs.** `simulate_batch()` starts the container once for a whole list. Every design can have
its own target:

```python
rows = problem.dataset["test"]
designs = model(rows)  # your generator
targets = [{key: row[key] for key in problem.conditions_keys} for row in rows]
results = problem.simulate_batch(designs, targets=targets)
```

**Was the design rewritten?** The thresholding and the repair can turn a poor proposal into a
different design. Random noise, for example, becomes a nearly solid body that even passes the print
check. An evaluation should therefore also report these three numbers of the result:

- `grey_fraction`: the share of elements with a density between 0.2 and 0.8;
- `thresholded_fraction`: the share of elements that the thresholding changes at all;
- `repaired_fraction`: the share of elements that the repair changes after that. For the designs of the
  dataset it is 0.

## Optimisation

`optimize()` runs the topology optimisation that made the dataset. It follows the formulation of
Koppen et al.: some motions are declared *compliant*, and the optimiser makes the other ones as stiff
as possible while the alphas of the compliant ones stay below their caps. It uses the method of moving
asymptotes, a density filter of 4 mm, and a projection that sharpens the design in the second half of
the 80 cycles.

| Field of the configuration | Meaning |
| --- | --- |
| `compliant` | the compliant motions, one to five of the six |
| `alpha_*` of the compliant motions | their caps |
| `alpha_*` of the other motions | not used by the optimiser, only by the objective in the history |
| `initial_design`, `seed` | the start, `"solid"` or `"random"`, if no starting point is given |
| `n_cycles` | number of cycles |

```python
row = problem.dataset["train"][0]
design, history = problem.optimize(config=problem.config_of_row(row))
```

`config_of_row()` gives the configuration that a dataset row was made with. It asks for 16 ranks; use
`{**problem.config_of_row(row), "ranks": 4}` on a smaller machine.

**Limits:**

- **One optimisation costs about 8 CPU-hours** (half an hour with 16 cores) and up to 24 GB of memory. Metrics that
  optimise every generated design, such as the optimality gaps of EngiOpt, are therefore not practical
  for this problem. Evaluate generated designs by simulating them.
- **A starting point is only a start.** A design that is passed to `optimize()` is blurred by the filter in
  the first cycle, and it is blurred again in all cycles of the first half. The result is not comparable
  with a run from the standard start.
- **The optimiser does not aim at the target response.** It treats caps as limits, and a design can end up
  softer than its cap.
- **The history belongs to the continuous density.** The returned design is thresholded by default, so its
  response is different.

## Dataset

The dataset is hosted at
[`svmarti/flexure_3d_v0`](https://huggingface.co/datasets/svmarti/flexure_3d_v0). Its card explains every
column. Each row has a request (the compliant motions with their caps, and the start), the design in both
forms, the three responses, quality checks and where the row comes from. The numbers on this page are those
of revision `4ffe96b1d0`, which is frozen; a larger dataset will get a new name.

The dataset was made on a Slurm cluster with tools that are not part of EngiBench. They are kept, with
instructions for extending the dataset, at the tag
[`flexure3d-dataset-v0`](https://github.com/svmarti/EngiBench/tree/flexure3d-dataset-v0/tools/flexure3d)
of the fork `svmarti/EngiBench`.

The requests are drawn from all sets of one to five compliant motions. Sets that differ only by exchanging x
and y are one class; there are 38. The caps are spread evenly on a logarithmic scale, independently for every motion.

| Split | Content |
| --- | --- |
| `train`, `val`, `test` | Finished optimisations with complete responses, whose design passes the print check, 80 / 10 / 10. Rows with the same compliant motions and caps are always in the same split. |
| `flagged` | All other rows: optimisations that stopped early, and designs that cannot be printed. They are valid pairs of a design and its response, but leave them out of training and evaluation. |

<!-- Numbers of the dataset, written by after_upload of the dataset tools (tag flexure3d-dataset-v0): begin -->

Number of rows:

| Compliant motions | `train` | `val` | `test` | `flagged` | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 55 | 7 | 9 | 2 | 73 |
| 2 | 178 | 23 | 22 | 2 | 225 |
| 3 | 318 | 40 | 42 | 2 | 402 |
| 4 | 207 | 26 | 28 | 1 | 262 |
| 5 | 65 | 7 | 7 | 1 | 80 |
| **all** | 823 | 103 | 108 | 8 | 1042 |

- The rows cover 38 of the 38 classes of compliant motions.
- The alphas lie between 0.002 and 0.975.
- The optimisations took 8.3 CPU-hours each, 8601 in total.
- Thresholding changes the alphas of a design. The largest of the six changes is 6 % in the median and at most 95 %.
- Requests that were run more than once: 73. The largest difference of an alpha between their runs is 1.2 % in the median and at most 65.7 %.

<!-- Numbers of the dataset: end -->

### Symmetry

The problem does not change when the cube is mirrored, or when x and y are exchanged. Every design
therefore has up to 16 images with a response that is known without a solve:

| Image | Design | Response |
| --- | --- | --- |
| Mirrored in x, y or z | `design[:, :, ::-1]`, `design[:, ::-1]`, `design[::-1]` | unchanged |
| x and y exchanged | `design.transpose(0, 2, 1)` | `tx` and `ty` change places, and so do `rx` and `ry` |

`engibench.problems.flexure3d.model.symmetry` has both as functions. The images are not in the dataset. Use them to
augment the training data, and keep all images of a design in the same split.

### How exact are the labels?

Simulating a stored design again gives the stored response up to the tolerance of the solver. We did this for
23 designs, one by one or in a batch, and most of them with 4 and with 16 ranks. The relative difference of an
alpha was below 1e-5 for all designs but one, and 2.5e-5 for that one.

The linear solver stops at a relative tolerance of 1e-6 for designs of 0 and 1, and of 1e-8 for continuous ones.
**As a rule, two alphas of the same design count as equal if they differ by less than 100 times this tolerance:**
1e-4 for a design of 0 and 1, and 1e-6 for a continuous one.

Repeating an *optimisation* gives a slightly different design, because rounding errors grow from cycle to cycle.
In most requests the alphas of two runs differ by about 1 %. Thin parts make it much more: where a few cells decide
whether a connection survives the thresholding, two runs can differ by tens of percent in an alpha. The column
`alpha_max_rel_diff` marks these designs; the dataset card has the numbers. This is noise of the optimiser and not
of the labels: every label belongs to the design in its own row.

Different designs can have the same response. Judge a generated design by its simulated response, not by its
distance to a design of the dataset.

### Reference levels

How close can a design come to a target? Median `alpha_error` of revision `4ffe96b1d0`, every design
simulated:

| Reference | Targets | Median `alpha_error` |
| --- | --- | ---: |
| The optimiser run twice on the same request: one run's design against the other's response | 150 ordered pairs of runs, all splits | 0.005 |
| The target's own design before thresholding, its continuous density | the 108 of `test` | 0.036 |
| The nearest training design: the row of `train` whose alphas are closest to the target in log-alpha | the 108 of `test` | 0.134 |

The first two show how exactly a response can be met at all. The third is a lookup that needs no model. In a
study that accompanied this problem, the 3D conditional GAN of EngiOpt (`cgan_cnn_3d`), trained on `train`, was
level with the lookup at best: its best run reached a median of 0.141 and was better on 51 of the 108 targets. Judge
every generator by simulating its designs, and report the lookup next to it.

## Licence

The dataset has the licence CC BY-NC-SA 4.0, like all datasets of EngiBench. The copy of `flexure_to` in
`engibench/problems/flexure3d/vendor/` is MIT, except its optimiser `mma.py`, which is GPL-3.0 like EngiBench.

## Citation

The optimisation follows the formulation of Koppen et al. The code `flexure_to` was written for the thesis of
Huber at the IDEAL Lab of ETH Zurich. If you use this problem or the dataset, please cite both:

```bibtex
@article{koppen2022simple,
  title={A simple and versatile topology optimization formulation for flexure synthesis},
  author={Koppen, S. and Langelaar, M. and van Keulen, F.},
  journal={Mechanism and Machine Theory},
  volume={172},
  pages={104743},
  year={2022},
  publisher={Elsevier},
  doi={10.1016/j.mechmachtheory.2022.104743}
}

@thesis{huber2026large,
  title={Large-Deflection Topology Optimization: An Open-Source Solver and Multi-Material 3D Printing},
  author={Huber, Elias},
  type={Bachelor's thesis},
  institution={ETH Zurich},
  year={2026}
}

@article{svanberg1987method,
  title={The method of moving asymptotes -- a new method for structural optimization},
  author={Svanberg, Krister},
  journal={International Journal for Numerical Methods in Engineering},
  volume={24},
  number={2},
  pages={359--373},
  year={1987},
  publisher={Wiley},
  doi={10.1002/nme.1620240207}
}
```
