# A fast flow surrogate that knows when to hand the problem back

Working out how a fluid seeps through rock means solving a partial differential
equation (Darcy flow) for every new rock sample. That is slow when thousands of
answers are needed. A neural network can learn to give the answer almost
instantly, but it can also be wrong without any warning.

This project builds all three pieces needed to study that trade-off:

1. an exact numerical solver, checked against problems with known answers,
2. a fast neural surrogate (a Fourier Neural Operator) trained on the solver's output,
3. a test of whether the surrogate can tell when it should not be trusted, so
   that those cases can be handed back to the solver.

Built with AI pair-programming (Claude Code); I reviewed and ran it.

## The problem

On the unit square, find the pressure `u(x, y)` such that

    -div( a(x, y) grad u ) = 1    inside,      u = 0 on the boundary.

`a(x, y)` is the permeability of the rock: how easily fluid passes through each
point. Every rock sample has a different `a`, and so a different `u`. The solver
maps `a` to `u` exactly (up to grid error) but takes time. The surrogate maps
`a` to `u` approximately, and much faster.

## The method

### 1. Solver (`darcy_uq/solver.py`)

The square is cut into `n x n` cells and the pressure is stored at each cell
centre. The flow between two neighbouring cells uses the harmonic mean of their
permeabilities, which is the right average for flow passing through two
materials one after the other. This is the standard 5-point finite-volume
scheme. It gives a sparse symmetric matrix, which is solved directly with
SciPy's sparse solver.

### 2. Verification (`tests/test_solver.py`)

A solver is only a reference if it is correct, so it is tested two ways.

- **Manufactured solution.** Pick a smooth pressure and a smooth, non-constant
  permeability, work out by hand the source term that makes them fit the
  equation, and check that the solver recovers the chosen pressure. The scheme
  is second-order accurate, so halving the cell size must cut the error by four.
  The test asserts an observed order between 1.9 and 2.1. The values below are
  printed by `convergence_study()` and do not depend on the machine:

  | grid | relative L2 error | observed order |
  |---|---|---|
  | 16 | 6.335e-03 | |
  | 32 | 1.591e-03 | 1.993 |
  | 64 | 3.983e-04 | 1.998 |
  | 128 | 9.961e-05 | 2.000 |

- **Known series solution.** For constant permeability the exact answer is a
  classical sine series. The solver is compared against it.

### 3. Data (`darcy_uq/fields.py`, `darcy_uq/data.py`)

Permeability fields are random: `a = exp(g)`, where `g` is a Gaussian random
field, a smooth random surface with a chosen bump size (correlation length) and
strength (standard deviation). `g` is made with the FFT by filtering white noise.

The surrogate is trained on one family of rocks and then tested on that family
and on three families it has never seen:

| name | what it is | why it is a fair test |
|---|---|---|
| `in_distribution` | correlation length 0.1, log-permeability standard deviation 1 | the training family |
| `ood_short_correlation` | correlation length 0.03 | much finer rock texture |
| `ood_high_variance` | standard deviation 2 | much stronger contrast between tight and open rock |
| `ood_channels` | two rock types with sharp edges, stretched into channels | jumps instead of smooth changes |

("ood" means out-of-distribution.) Each sample is solved exactly. Generation
runs in parallel across CPU cores and the results are cached in `data/`, so a
second run does not solve anything again. Every sample has its own random
stream built from (dataset seed, sample index), so the data is the same no
matter how many processes produce it.

### 4. Surrogate (`darcy_uq/fno.py`, `darcy_uq/train.py`)

The surrogate is a Fourier Neural Operator, written here in about 80 lines of
PyTorch with no operator-learning library. A normal convolution mixes each
point with its close neighbours. A Fourier layer instead moves the whole field
to Fourier space, applies learned weights to the lowest frequencies, and moves
back, so every point sees the whole domain in one layer. That suits pressure,
which depends on the rock everywhere.

The input is the log-permeability (rescaled) plus the x and y coordinates. The
output is the pressure (rescaled back). The loss is the relative L2 error. The
rescaling numbers come from the training set only.

Two simple baselines with no neural network give context:

- **uniform rock**: pretend each sample is uniform with its geometric-mean
  permeability, for which the answer is a single precomputed field divided by
  one number,
- **mean training solution**: predict the same average field for every input.

### 5. Uncertainty from an ensemble

Five copies of the surrogate are trained. They differ only in their random seed
(starting weights and batch order). Where the training data pins the answer
down, the five tend to agree. Where it does not, they tend to disagree. The
uncertainty of a case is therefore measured as

    || standard deviation across members ||  /  || mean of the members ||

and the prediction is the mean of the members.

### 6. Selective prediction

The most uncertain X% of cases are handed back to the exact solver. Those cases
then have zero error but cost a full solve. The run reports, for X = 5, 10, 20
and 50, the mean error that remains and the speed of the combined system, and
compares against handing back a random X% (no information) and against handing
back the truly worst X% (the best any uncertainty measure could do).

This is judged on three groups of test cases:

- `in_distribution`: only rocks from the training family,
- `mostly_familiar_stream`: the whole in-distribution test set plus a few cases
  from each unseen family, so that about 10% of the stream is unfamiliar. This
  is the situation a deployed surrogate is most likely to meet,
- `all_sets_pooled`: all four test sets together, so three quarters are unfamiliar.

### What the run measures

- Mean and median relative L2 error on every test set, for one surrogate, the
  ensemble mean, and both baselines.
- Seconds per sample for the solver on one CPU core and for the surrogate
  batched on the device, and the speed-up.
- Whether uncertainty tracks error: Spearman rank correlation, the share of the
  worst 10% of errors that fall in the most uncertain 10%, and the AUROC for
  telling unseen-family inputs from training-family inputs by uncertainty alone.
- The selective-prediction table described above.
- Hardware, library versions, sizes, epochs, wall-clock times and all seeds.

## How to run

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

**Tests** (about 15 seconds, CPU only):

    pytest -q

**Smoke run** (well under a minute on a laptop CPU; 32 x 32 grid, 256 training
samples, 2 members, 3 epochs). It exercises every stage. Its numbers are not
results, they only show that the pipeline works:

    python run.py --smoke

**Full run** (128 x 128 grid, 10,000 training samples, 1,000 test samples per
set, 5 members, 40 epochs each). It uses a CUDA GPU automatically when one is
present:

    python run.py --full --out out --workers 24

Set `--workers` to the number of CPU cores you actually have. Every size is an
option (`--grid`, `--n-train`, `--n-test`, `--n-ood`, `--members`, `--epochs`,
...); see `python run.py --help`.

The run writes, into the `--out` folder:

- `metrics.json`: every number, plus settings, seeds, hardware and timings,
- `RESULTS.md`: the same numbers as readable tables,
- `fig_examples.png`, `fig_uncertainty_vs_error.png`,
  `fig_selective_prediction.png`, `fig_training.png`,
- `per_sample.npz`: the error and the uncertainty of every single test case,
- `checkpoints/member_k.pt`: one file per trained member.

**Resuming.** Datasets found in `data/` are loaded, not regenerated. A member
whose checkpoint matches the current settings is loaded, not retrained. If a
run is interrupted, run the same command again.

## Guards against silent mistakes

- Every dataset has its own seed, and the run stops if any training field also
  appears in the validation set or in a test set.
- Rescaling statistics are computed from the training set only.
- The validation set is only printed during training. It is not used to pick a
  model or to stop early, and the test sets are never seen before evaluation.
- A unit test checks that the unseen families really differ from the training
  family.
- The solver is timed in a separate single-thread process with nothing else
  running. The time covers building the matrix and solving it.
- The surrogate is timed after a warm-up pass. The time covers moving a batch
  to the device, the forward passes, the uncertainty score, and moving the
  results back.

## Results

See RESULTS.md

## Limits of this study

- The speed comparison is one CPU core against one GPU. It answers "what do I
  gain by using this surrogate on this machine", not "which algorithm is faster
  on equal hardware".
- The reference is a direct sparse solver. A multigrid solver would be faster
  on large grids and would shrink the speed-up.
- An ensemble of five costs five forward passes. The single-surrogate speed is
  reported separately for that reason.
- The "truth" is the solver's answer on the same grid, so the surrogate learns
  the discrete solution, including its small grid error.
- Ensemble disagreement is a ranking signal, not a calibrated probability.
- One equation, two dimensions, steady state, a fixed source term, and three
  hand-picked unseen families. Other shifts may behave differently.

## Layout

    run.py                  entry point (--smoke or --full)
    darcy_uq/
      solver.py             finite-volume solver and its verification helpers
      fields.py             random permeability fields and the four families
      data.py               parallel dataset generation, caching, solver timing
      fno.py                the Fourier Neural Operator
      train.py              normalisation, training, ensemble prediction, surrogate timing
      baselines.py          the two non-neural baselines
      metrics.py            error, uncertainty and selective-prediction metrics
      plots.py              the figures
      report.py             writes RESULTS.md from the metrics
      pipeline.py           runs every stage in order
    tests/                  pytest suite (solver, fields, data, surrogate, metrics)
    ci/github-actions.yml   continuous-integration workflow

To enable continuous integration on GitHub, copy `ci/github-actions.yml` to `.github/workflows/`.

## License

MIT, see `LICENSE`.
