# Dataset tools of Flexure3D

These tools made version 0 of the Flexure3D dataset,
[`svmarti/flexure_3d_v0`](https://huggingface.co/datasets/svmarti/flexure_3d_v0) (1,042 rows), on the
Euler cluster of ETH Zurich in December 2026. They are not part of EngiBench: the problem itself,
`engibench/problems/flexure3d/`, went to the lab's repository without them. The tag
`flexure3d-dataset-v0` of the fork [`svmarti/EngiBench`](https://github.com/svmarti/EngiBench) marks the
state that built and checked version 0. This file says how to extend the dataset with them.

**Version 0 is frozen.** The documentation page, the reference value of the shared test and the results
of the accompanying ML study refer to it. A larger dataset is a new one with a new id, for example
`flexure_3d_v1`: the builder draws the splits again from all rows, so adding rows to version 0 would
change its `test` split under existing results.

## What you need

| What | Notes |
| --- | --- |
| A Slurm cluster with Apptainer | Written for and run on Euler (Slurm 25.05, Apptainer 1.5). Site values come from one environment file. The scripts expect `$SCRATCH`, node-local disk (`--tmp`), and nodes with 16 free cores and 48 GB |
| The image | `docker://firedrakeproject/firedrake:2026.4.2` as an Apptainer file, about 2.5 GB |
| A clone of `IDEALLab/TO_fixtures` at tag `v1.5.2` | The repository is private; ask the IDEAL Lab for access. The job scripts run `flexure_to` from this clone and record its commit in every row. The copy in `engibench/problems/flexure3d/vendor/` has the same files, but the scripts do not use it (see "Open ends" below) |
| A clone of `IDEALLab/EngiOpt` | Only because `check_env.sh` requires one; any branch |
| Your own fork of EngiBench | The scripts travel by git, and `check_env.sh` requires a branch named `feat/flexure3d` whose `origin` is not `IDEALLab/EngiBench` |
| Compute | 8.3 CPU-hours per design on average (median 7.9; 16 cores, about 30 minutes). A block of 100 designs takes about 3 hours with 20 jobs at once; blocks 3 to 10 (800 jobs) took 6,813 CPU-hours and 25.9 hours from the submission to the last end |
| A machine for building | Python 3.10 or later with this repository installed: `pip install -e ".[flexure3d]"` (with `datasets` and `huggingface_hub`). It needs no container and no Firedrake |
| The rows of version 0 | Only if the new dataset is to contain them: the dataset repository [`svmarti/flexure_3d_v0_rows`](https://huggingface.co/datasets/svmarti/flexure_3d_v0_rows) (step 6) |

## Layout

| Path | Content |
| --- | --- |
| `dataset/sample_spec.py` | One request as a run file of `flexure_to`; the format of a batch file |
| `dataset/sampler.py` | Draws the requests of a block of 100 |
| `dataset/assemble_row.py`, `dataset/reevaluate.py` | Run in the jobs: assemble a row, solve the discrete design as a plain 0/1 field |
| `dataset/verify_rows.py` | Checks collected rows against the other files of their samples |
| `dataset/build_hf_dataset.py`, `dataset/dataset_card.md` | Builds the dataset folder with its card from verified rows, and uploads it |
| `dataset/check_dataset.py` | Checks a built dataset folder, and the Hub against it |
| `dataset/rows_archive.py` | Packs the verified rows into one archive for a repository of their own, and uploads it |
| `after_upload.py` | Renews the numbers on the documentation page and the reference value of the shared `simulate` test |
| `euler/` | The cluster scripts: environment check, submit, status, collect, and the job itself (`flexure_job.sh`). The comment at the top of each explains it; the ones you run also print it with `--help` |
| `specs/` | The batch files that ran: the pilot `t03`, the solver-limit test `itertest`, blocks 1 to 10, the reruns of block 1, and the plan of blocks 2 onwards (`plans/from_block002.json`) |
| `check/`, `evaluate/` | Checks of the problem on the cluster (tasks T07 and T09; `submit_check.sh branch` checks a clean checkout of a branch), and the simulation of generated designs for the ML study |
| `runs/t01/` | Run files of the first timing tests |
| `tests/flexure3d/` (top folder) | The tests of these tools: `pytest tests/flexure3d` |

## One-time setup

**Your fork (locally).** Make a branch `feat/flexure3d` from the tag in your own fork of EngiBench, and push
it. All changes (new batch files, fixes) are committed there and pulled on the cluster:

```bash
git clone https://github.com/<you>/EngiBench.git && cd EngiBench
git fetch https://github.com/svmarti/EngiBench.git tag flexure3d-dataset-v0
git switch -c feat/flexure3d flexure3d-dataset-v0 && git push -u origin feat/flexure3d
```

**The cluster**, on a login node (the compute nodes have no internet):

```bash
git clone --branch feat/flexure3d https://github.com/<you>/EngiBench.git ~/EngiBench
git clone git@github.com:IDEALLab/TO_fixtures.git ~/TO_fixtures && git -C ~/TO_fixtures switch --detach v1.5.2
git clone https://github.com/IDEALLab/EngiOpt.git ~/EngiOpt
mkdir -p ~/containers && apptainer pull ~/containers/firedrake-2026.4.2.sif docker://firedrakeproject/firedrake:2026.4.2
```

Then the environment file, outside every clone (its header explains every variable):

```bash
mkdir -p ~/.config/flexure3d
cp ~/EngiBench/tools/flexure3d/euler/euler_env.example ~/.config/flexure3d/euler_env
chmod 600 ~/.config/flexure3d/euler_env
bash ~/EngiBench/tools/flexure3d/euler/check_env.sh
```

`check_env.sh` must end with "all checks passed". Every other script runs it first and stops if it fails.

## Extending the dataset

The cluster commands run from `~/EngiBench/tools/flexure3d`, the local ones from the top folder of the
repository.

### 1. Draw the blocks (locally)

```bash
cd tools/flexure3d
python -m dataset.sampler 11 12 13 --plan specs/plans/from_block002.json --out-dir specs
```

This writes `specs/block011.json` and so on. The master seed and the number of a block determine it
completely: drawing blocks 3 and 10 again gives the committed files byte for byte. Blocks 11 onwards
continue the sequences of blocks 1 to 10, so no cap vector comes twice. A block has 100 requests over
the 38 classes, 7 of them repeated under a second name to measure the repeat noise. Commit the new
files and push them, then `git pull` on the cluster: the cluster and the verification below must
read the same batch files.

### 2. Submit (cluster)

```bash
bash euler/submit_batch.sh --dry-run specs/block0{11..13}.json
bash euler/submit_batch.sh specs/block0{11..13}.json
```

The dry run checks everything and prints what would be submitted, with Slurm's estimate. All files
given make one job array with at most 20 jobs running at once (`max_running` in the batch file). Each
job optimises one request (80 cycles), evaluates the result, solves the discrete design, writes the
row and copies it to `$FLEXURE_STORE`. Submitting the same files again submits only what is missing
and resumes interrupted runs.

### 3. Watch (cluster)

```bash
bash euler/status_batch.sh --short block011 block012 block013
```

Without `--short` it lists every job and its outcome, and appends that to `status.log` in the batch's
folder. Look at it after the first hour (see "Lessons"); `outcome.txt` of a sample says how its latest
start ended.

### 4. Collect (cluster)

```bash
bash euler/collect_batch.sh --no-snapshots block011
```

It writes `~/block011_results.tar.gz` (about 15 MB per block) with the rows, the small files and the
scheduler's final accounting, and copies the accounting into the store. Collect each batch alone,
within 15 days: `$SCRATCH` is purged after that. Copy the archives to your machine.

### 5. Verify (locally)

```bash
mkdir -p runs
tar -xzf block011_results.tar.gz -C runs && mv runs/MANIFEST.txt runs/MANIFEST_block011.txt
python -m tools.flexure3d.dataset.verify_rows --runs runs --out rows block011 block012 block013
```

Every row is checked against the evaluation reports, the history, the settings and the accounting of
its run, and copied to `rows/<batch>/<sample>/` if it agrees. The last line must say "0 row(s) with
problems". Samples without a row are listed with their last outcome; `submit_batch.sh` leaves out runs
that ended without a cycle unless it is given `--retry-failed`. Only the pilot (`t03`) and block 1 ran
with the solver's old limit of 300 iterations; to verify them again, add `--old-limit`.

A run that stopped early (1 of 897 with the limit of 1,000) is valid but lands in `flagged`. To
repeat it, write a batch file like `specs/block001-rerun.json`: the sample id gets the suffix `-rerun`,
and the request stays the same, so both rows share a `request_id`.

### 6. Build the dataset (locally)

First give the new dataset its id: the builder, the upload, `check_dataset --hub` and `after_upload` all
read it from `DATASET_ID` in `engibench/problems/flexure3d/v0.py`. In the lab's EngiBench a new dataset
means a new version of the problem; agree with the maintainers how.

To include version 0, put its rows next to the new ones. They are in the dataset repository
[`svmarti/flexure_3d_v0_rows`](https://huggingface.co/datasets/svmarti/flexure_3d_v0_rows) (98 MB, no
login needed):

```bash
hf download svmarti/flexure_3d_v0_rows --repo-type dataset --local-dir v0_rows
(cd v0_rows && sha256sum -c SHA256SUMS && tar -xzf flexure_3d_v0_rows.tar.gz)
cp -r v0_rows/rows/* rows/
```

`sha256sum` must say `OK`. This adds 13 batch folders to `rows/`: `t03`, `itertest`, `block001`,
`block001-rerun` and `block002` to `block010`. Version 0 was built from exactly these, and built from them
alone the builder gives the data files of revision `4ffe96b1d0` again, byte for byte. Then build and check:

```bash
python -m tools.flexure3d.dataset.build_hf_dataset --status "Version 1: ..." --out flexure_3d_v1 rows/*
python -m tools.flexure3d.dataset.check_dataset flexure_3d_v1 --rows rows
```

`ROWS` folders are given one per batch. The builder prints the rows per split and every flagged row with its reason, writes the card with
all its tables, and loads the folder again to check it. `check_dataset` compares every column with the
verified rows, thresholds every design again, and looks for paths and names in the texts; it must end
with "paths, user or node names, addresses: none".

### 7. Upload (locally)

Log in with a token that may write to the dataset's organisation (`hf auth login`), then add `--push` to
the build command of step 6. It creates the dataset if needed, public, and replaces its files. Check it
afterwards without a login:

```bash
python -m tools.flexure3d.dataset.check_dataset flexure_3d_v1 --rows rows --hub
```

Name the Hub revision (`revision ...` in its first line) wherever you report results.

Then publish the rows of the new version, so that the next one can build on them. This writes the archive,
its checksum and a README into a folder, and uploads it to `<DATASET_ID>_rows`:

```bash
python -m tools.flexure3d.dataset.rows_archive pack rows --out rows_upload --revision <the Hub revision>
python -m tools.flexure3d.dataset.rows_archive push rows_upload
```

Before you push, look through the texts of a few rows for anything personal; the rows of version 0 were
scanned field by field and hold no paths, user, host or account names, and no job ids.

### 8. Renew the page and the reference value (locally)

```bash
python -m tools.flexure3d.after_upload
python -m tools.flexure3d.after_upload --check
```

It reads the dataset from the Hub and rewrites the numbers between two comments in
`docs/problems/flexure3d.md` and the reference value in
`tests/reference/simulate/problems.flexure3d.v0.Flexure3D.json`. Commit both. They belong to the
problem, which lives in the lab's EngiBench: carry the two changes over in a pull request there. Then
run `pytest -m slow tests/test_flexure3d.py` where a container runtime is available.

## Lessons from version 0

- **A job whose rank fails before the first cycle waits until its time limit.** Two jobs of blocks 6 and
  9 had one rank fail while the mesh was built; the other ranks waited for 3.5 hours, the limit of the run.
  A third job wrote no line of its own log in 4 hours. These **three jobs cost 176 CPU-hours** and gave no
  row. A check that stops a run without a first cycle after 30 minutes was decided for any further block
  but is not written yet: add it to `euler/flexure_job.sh` (where `flexure_to run` starts) before the next
  block, and test it with a stand-in.
- Other than that, 997 of 1,000 production jobs gave a row, and 996 of them pass the print check. No run
  of blocks 3 to 10 needed a rescue or a load reduction, and no job was restarted.
- **The repeat noise comes from thin parts.** Two runs of the same request differ by about 1 % in an alpha,
  but by about 20 % where a few cells decide whether a thin connection survives the thresholding (11 % of
  the designs). The card shows both.
- **Euler's group memory limit** (`QOSGrpMemLimit`) can hold jobs back for a minute or two; 20 jobs of 16
  cores and 48 GB ran together without waiting.

## Open ends

- **The copy of `flexure_to` in the package is not used by the job scripts.** It has the same files as
  `TO_fixtures` at `v1.5.2`, but `check_env.sh` checks for a git clone at that tag, and `flexure_to` takes
  the commit that goes into every row from the git checkout it runs in. Using the copy needs a change to
  both, and a decision what the rows then record as `flexure_to_commit`.
- The check of a run without a first cycle (see "Lessons").
