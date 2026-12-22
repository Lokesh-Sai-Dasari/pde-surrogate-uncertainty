"""Turns the metrics dictionary into a readable Markdown report."""


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _pct(value):
    return f"{100 * value:.2f}%"


def write_results_markdown(metrics, path):
    """Write out/RESULTS.md from the metrics dictionary produced by the run."""
    config, timing, hardware = metrics["config"], metrics["timing"], metrics["hardware"]
    parts = [f"# Results ({metrics['mode']} run)", ""]
    if metrics["mode"] == "smoke":
        parts += ["**Smoke-scale run.** Tiny grid, tiny dataset, a few epochs. These numbers "
                  "only show that every stage of the pipeline runs. They are not results.", ""]

    parts += ["## Setup", "", _table(["item", "value"], [
        ["grid", f"{config['grid']} x {config['grid']}"],
        ["training / validation samples", f"{config['n_train']} / {config['n_val']}"],
        ["in-distribution test samples", config["n_test"]],
        ["samples per out-of-distribution set", config["n_ood"]],
        ["ensemble members", config["members"]],
        ["epochs per member", config["epochs"]],
        ["FNO width / modes / layers / padding",
         f"{config['width']} / {config['modes']} / {config['layers']} / {config['padding']}"],
        ["trainable parameters per member", metrics["parameters_per_member"]],
        ["batch size / learning rate / mixed precision",
         f"{config['batch_size']} / {config['lr']} / {config['amp']}"],
        ["device", hardware["device"]],
        ["torch", hardware["torch"]],
        ["CPU cores seen / worker processes", f"{hardware['cpu_count']} / {config['workers']}"],
        ["dataset seeds", ", ".join(f"{k} {v}" for k, v in metrics["seeds"]["datasets"].items())],
        ["member seeds", ", ".join(str(seed) for seed in metrics["seeds"]["members"])],
    ]), ""]

    check = metrics["solver_verification"]
    parts += ["## Solver verification", "",
              "Manufactured solution with a smooth, variable permeability. "
              "The error should fall by 4x each time the grid is doubled (order 2).", "",
              _table(["grid", "relative L2 error", "observed order"],
                     [[n, f"{e:.3e}", "" if k == 0 else f"{check['observed_orders'][k - 1]:.3f}"]
                      for k, (n, e) in enumerate(zip(check["grids"], check["relative_l2_errors"]))]),
              "",
              f"Constant permeability against the exact series solution on a "
              f"{check['series_check_grid']} grid: relative L2 error "
              f"{check['series_check_relative_l2_error']:.3e}.", ""]

    methods = [("single_member", "one FNO"), ("ensemble_mean", "ensemble mean"),
               ("baseline_uniform_rock", "baseline: uniform rock"),
               ("baseline_mean_solution", "baseline: mean training solution")]
    parts += ["## Accuracy (relative L2 error, mean / median)", "",
              _table(["test set"] + [label for _, label in methods],
                     [[name] + [f"{_pct(acc[key]['mean'])} / {_pct(acc[key]['median'])}"
                                for key, _ in methods]
                      for name, acc in metrics["accuracy"].items()]), ""]

    parts += ["## Speed", "", _table(["method", "seconds per sample", "speed-up over solver"], [
        ["exact solver, one CPU core", f"{timing['solver_seconds_per_sample']:.3e}", "1x"],
        [f"one FNO, batched on {hardware['device']}",
         f"{timing['surrogate_single_seconds_per_sample']:.3e}", f"{timing['speedup_single_member']:.0f}x"],
        [f"ensemble of {config['members']}, batched on {hardware['device']}",
         f"{timing['surrogate_ensemble_seconds_per_sample']:.3e}", f"{timing['speedup_ensemble']:.0f}x"],
    ]), "",
              f"Solver time is assembly plus direct solve, averaged over "
              f"{timing['solver_samples_timed']} samples in a separate single-thread process. "
              f"Surrogate time covers moving a batch of {config['eval_batch_size']} to the device, "
              "the forward passes, the uncertainty score, and moving results back, after a warm-up pass.",
              "",
              f"Wall-clock: data generation {timing['generation_seconds_total']:.1f}s with "
              f"{timing['generation_workers']['train']} worker processes "
              f"({timing['generation_note']}), training {timing['training_seconds_total']:.1f}s in total "
              f"({', '.join(f'{s:.1f}s' for s in timing['training_seconds_per_member'])} per member), "
              f"whole run {timing['total_seconds']:.1f}s.", ""]

    unc = metrics["uncertainty"]
    parts += ["## Does the uncertainty mean anything?", "",
              "Uncertainty of a case = how much the ensemble members disagree "
              "(norm of their standard deviation divided by the norm of their mean).", "",
              _table(["test set", "cases", "Spearman (uncertainty vs error)",
                      "worst 10% of errors found in most uncertain 10%",
                      "AUROC: out-of-distribution vs in-distribution"],
                     [[name, u["cases"], f"{u['spearman']:.3f}", _pct(u["worst10_in_most_uncertain10"]),
                       f"{u['auroc_vs_in_distribution']:.3f}" if "auroc_vs_in_distribution" in u else "n/a"]
                      for name, u in unc.items()]), "",
              "Chance level is 0 for Spearman, 10% for the overlap, 0.5 for AUROC. "
              "`all_sets_pooled` is every test set together. `mostly_familiar_stream` is the whole "
              "in-distribution test set plus the first few cases of each out-of-distribution set, "
              f"so that about {100 * metrics['unseen_share_in_mostly_familiar_stream']:.0f}% of it "
              "comes from unseen families.", ""]

    parts += ["## Selective prediction", "",
              "The most uncertain cases are handed back to the exact solver (error 0, but the "
              "solver's cost). Mean error is over all cases. \"Random\" defers the same number "
              "of cases without looking at the uncertainty; \"oracle\" defers the truly worst cases.", ""]
    for name, rows in metrics["selective_prediction"].items():
        parts += [f"### {name}", "",
                  f"{metrics['uncertainty'][name]['cases']} cases.", "",
                  _table(["deferred", "mean error (by uncertainty)", "mean error (random)",
                          "mean error (oracle)", "mean error on kept cases", "hybrid speed-up over solver"],
                         [[f"{100 * r['defer_fraction']:.0f}%", _pct(r["hybrid_mean_error"]),
                           _pct(r["random_hybrid_mean_error"]), _pct(r["oracle_hybrid_mean_error"]),
                           _pct(r["retained_mean_error"]), f"{r['speedup_vs_solver']:.1f}x"]
                          for r in rows]), ""]

    parts += ["## Figures", "", "- `fig_examples.png`", "- `fig_uncertainty_vs_error.png`",
              "- `fig_selective_prediction.png`", "- `fig_training.png`", "",
              "All numbers above are also in `metrics.json`.", ""]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(parts))
