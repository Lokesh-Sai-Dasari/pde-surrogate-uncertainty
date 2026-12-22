# Results

Every number here is copied from `out/RESULTS.md` and `out/metrics.json`, which the run below wrote. Nothing is estimated.

## The run

| | |
|---|---|
| Command | `python run.py --full --out out --workers 24` |
| Date | 2026-12-22 (UTC) |
| Hardware | One NVIDIA RTX A5000 (24 GB), 24 CPU cores, 48 GB RAM (UW–Madison CS EFabric cluster) |
| Software | Python 3.12, torch 2.16.0+cu132 |
| Wall time | 2,732 s in total: 48.6 s to generate all data on 24 worker processes, 2,645.9 s of training (about 528 s per member) |

## What it shows, in short

1. **The solver is right.** On a problem with a known answer its error falls by 4x each time the grid is doubled (observed order 1.993, 1.998, 2.000), which is what the method should do.
2. **On the kind of rock it was trained on, the surrogate is accurate and fast.** The ensemble's mean error is 0.96%, against 27.63% for the simple "treat the rock as uniform" baseline. One network answers 67x faster than the solver; the ensemble of five answers 13x faster.
3. **On unfamiliar rock it is badly wrong, and it gives no error message.** Mean error rises to 9.06%, 18.77% and 48.89% on the three unseen families. On rock with sharp channels the surrogate is worse than the uniform-rock baseline (48.89% against 40.59%).
4. **The ensemble's disagreement gives it away.** Disagreement alone separates unfamiliar rock from familiar rock almost perfectly: the AUROC is 1.0 for the short-correlation and channel families and 0.99999 for the high-variance family, where a handful of the one million unfamiliar-versus-familiar pairings are ordered the wrong way.
5. **That makes a safe hybrid possible.** In a stream where about 10% of cases are unfamiliar, sending the 10% most uncertain cases back to the exact solver cut the mean error from 3.42% to 0.87%, while sending a random 10% only reached 3.07%. The hybrid was still 5.7x faster than solving everything exactly.
6. **Inside one family the uncertainty is a weak guide.** It ranks errors well on familiar rock (Spearman 0.571) and on channels (0.782), but on the short-correlation family it carries almost no information (Spearman 0.071, and only 10% of the worst cases are among the most uncertain 10%, which is chance level).

## Setup

| item | value |
|---|---|
| grid | 128 x 128 |
| training / validation samples | 10000 / 500 |
| in-distribution test samples | 1000 |
| samples per out-of-distribution set | 1000 |
| ensemble members | 5 |
| epochs per member | 40 |
| FNO width / modes / layers / padding | 32 / 12 / 4 / 16 |
| trainable parameters per member | 2368001 |
| batch size / learning rate / mixed precision | 32 / 0.001 / False |
| device | cuda (NVIDIA RTX A5000) |
| torch | 2.16.0+cu132 |
| CPU cores seen / worker processes | 64 / 24 |
| dataset seeds | train 1000, val 2000, test_in_distribution 3000, test_ood_short_correlation 4000, test_ood_high_variance 5000, test_ood_channels 6000 |
| member seeds | 100, 101, 102, 103, 104 |

The run checked that no training field appears in any other dataset.

## Solver verification

Manufactured solution with a smooth, variable permeability. The error should fall by 4x each time the grid is doubled (order 2).

| grid | relative L2 error | observed order |
|---|---|---|
| 16 | 6.335e-03 |  |
| 32 | 1.591e-03 | 1.993 |
| 64 | 3.983e-04 | 1.998 |
| 128 | 9.961e-05 | 2.000 |

Constant permeability against the exact series solution on a 64 grid: relative L2 error 5.636e-04.

## Accuracy (relative L2 error, mean / median)

| test set | one FNO | ensemble mean | baseline: uniform rock | baseline: mean training solution |
|---|---|---|---|---|
| in_distribution | 1.22% / 1.07% | 0.96% / 0.81% | 27.63% / 26.39% | 33.82% / 31.32% |
| ood_short_correlation | 11.94% / 10.97% | 9.06% / 8.33% | 13.86% / 13.50% | 15.27% / 14.58% |
| ood_high_variance | 19.41% / 14.24% | 18.77% / 13.58% | 61.44% / 60.19% | 75.10% / 69.24% |
| ood_channels | 46.67% / 42.55% | 48.89% / 44.13% | 40.59% / 40.29% | 49.58% / 42.92% |

## Speed

| method | seconds per sample | speed-up over solver |
|---|---|---|
| exact solver, one CPU core | 3.115e-02 | 1x |
| one FNO, batched on cuda (NVIDIA RTX A5000) | 4.678e-04 | 67x |
| ensemble of 5, batched on cuda (NVIDIA RTX A5000) | 2.381e-03 | 13x |

Solver time is assembly plus direct solve, averaged over 100 samples in a separate single-thread process. Surrogate time covers moving a batch of 64 to the device, the forward passes, the uncertainty score, and moving results back, after a warm-up pass.

## Does the uncertainty mean anything?

Uncertainty of a case = how much the ensemble members disagree (norm of their standard deviation divided by the norm of their mean).

| test set | cases | Spearman (uncertainty vs error) | worst 10% of errors found in most uncertain 10% | AUROC: out-of-distribution vs in-distribution |
|---|---|---|---|---|
| in_distribution | 1000 | 0.571 | 39.00% | n/a |
| ood_short_correlation | 1000 | 0.071 | 10.00% | 1.000 |
| ood_high_variance | 1000 | 0.457 | 13.00% | 1.000 |
| ood_channels | 1000 | 0.782 | 62.00% | 1.000 |
| all_sets_pooled | 4000 | 0.700 | 63.75% | 1.000 |
| mostly_familiar_stream | 1111 | 0.686 | 98.20% | n/a |

Chance level is 0 for Spearman, 10% for the overlap, 0.5 for AUROC. `all_sets_pooled` is every test set together. `mostly_familiar_stream` is the whole in-distribution test set plus the first few cases of each out-of-distribution set, so that about 10% of it comes from unseen families.

## Selective prediction

The most uncertain cases are handed back to the exact solver (error 0, but the solver's cost). Mean error is over all cases. "Random" defers the same number of cases without looking at the uncertainty; "oracle" defers the truly worst cases.

### in_distribution (1000 cases)

| deferred | mean error (by uncertainty) | mean error (random) | mean error (oracle) | mean error on kept cases | hybrid speed-up over solver |
|---|---|---|---|---|---|
| 0% | 0.96% | 0.96% | 0.96% | 0.96% | 13.1x |
| 5% | 0.87% | 0.92% | 0.83% | 0.92% | 7.9x |
| 10% | 0.80% | 0.87% | 0.74% | 0.89% | 5.7x |
| 20% | 0.68% | 0.77% | 0.60% | 0.85% | 3.6x |
| 50% | 0.37% | 0.48% | 0.31% | 0.74% | 1.7x |

### all_sets_pooled (4000 cases)

| deferred | mean error (by uncertainty) | mean error (random) | mean error (oracle) | mean error on kept cases | hybrid speed-up over solver |
|---|---|---|---|---|---|
| 0% | 19.42% | 19.42% | 19.42% | 19.42% | 13.1x |
| 5% | 15.32% | 18.45% | 14.94% | 16.12% | 7.9x |
| 10% | 13.13% | 17.48% | 11.94% | 14.59% | 5.7x |
| 20% | 10.86% | 15.54% | 7.55% | 13.57% | 3.6x |
| 50% | 4.99% | 9.71% | 2.03% | 9.98% | 1.7x |

### mostly_familiar_stream (1111 cases)

| deferred | mean error (by uncertainty) | mean error (random) | mean error (oracle) | mean error on kept cases | hybrid speed-up over solver |
|---|---|---|---|---|---|
| 0% | 3.42% | 3.42% | 3.42% | 3.42% | 13.1x |
| 5% | 1.77% | 3.24% | 1.30% | 1.87% | 7.9x |
| 10% | 0.87% | 3.07% | 0.86% | 0.96% | 5.7x |
| 20% | 0.71% | 2.73% | 0.65% | 0.89% | 3.6x |
| 50% | 0.38% | 1.71% | 0.32% | 0.76% | 1.7x |

## Caveats

- **The speed-up is modest because the problem is small.** A 128 x 128 solve takes only 31 ms, so the surrogate saves tens of times, not thousands. The gap would grow on larger grids or in 3D, which this project did not run.
- **A perfect AUROC says the unseen families are easy to tell apart, not that the method is perfect.** The three families were chosen to be clearly different from the training rock. Rock that differs only slightly would be harder to flag, and that was not tested.
- **Disagreement is a ranking, not a calibrated error bar.** It says which cases to distrust; it does not say how large the error is.
- **One training run.** Five members with fixed seeds, one dataset draw; no repeat runs, so there are no error bars on these numbers.
- **The mostly-familiar stream has only 111 unfamiliar cases** (37 per family), so its numbers are the least certain in this file.
- The figures (`fig_examples.png`, `fig_uncertainty_vs_error.png`, `fig_selective_prediction.png`, `fig_training.png`), the trained weights and `metrics.json` stay in the run's `out/` folder and are not committed; `python run.py --full` reproduces them.
