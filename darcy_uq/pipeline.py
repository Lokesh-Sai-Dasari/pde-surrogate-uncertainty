"""The whole experiment from start to finish: data, training, evaluation, report."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from . import metrics, plots
from .baselines import mean_solution_baseline, uniform_rock_baseline
from .data import DatasetSpec, build_datasets, count_shared_samples, time_solver_single_core
from .fields import IN_DISTRIBUTION, OUT_OF_DISTRIBUTION
from .fno import FNO2d
from .report import write_results_markdown
from .solver import convergence_study, series_solution_constant, solve_darcy
from .train import Normalizer, predict_ensemble, time_surrogate, train_member

# Default sizes of the two run modes. Every entry can be changed on the command line.
MODE_DEFAULTS = {
    "smoke": dict(grid=32, n_train=256, n_val=32, n_test=64, n_ood=64, members=2, epochs=3,
                  batch_size=4, lr=3e-3, width=16, modes=8, layers=3),
    "full": dict(grid=128, n_train=10000, n_val=500, n_test=1000, n_ood=1000, members=5, epochs=40,
                 batch_size=32, lr=1e-3, width=32, modes=12, layers=4),
}

# Every dataset has its own seed, so no sample can appear in two datasets.
DATASET_SEEDS = {"train": 1000, "val": 2000, "test_in_distribution": 3000,
                 "test_ood_short_correlation": 4000, "test_ood_high_variance": 5000,
                 "test_ood_channels": 6000}
MEMBER_BASE_SEED = 100          # member k is trained with seed MEMBER_BASE_SEED + k
DEFER_FRACTIONS = (0.0, 0.05, 0.10, 0.20, 0.50)
SOLVER_SAMPLES_TIMED = 100
UNSEEN_SHARE = 0.10             # share of unseen-family cases in the "mostly familiar" stream


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Darcy-flow surrogate with uncertainty checks")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="tiny end-to-end check on the CPU")
    mode.add_argument("--full", action="store_true", help="the real experiment (GPU recommended)")
    parser.add_argument("--out", default="out", help="folder for metrics, report, figures, checkpoints")
    parser.add_argument("--data", default="data", help="folder for the cached datasets")
    parser.add_argument("--grid", type=int, help="cells per side (full default 128)")
    parser.add_argument("--n-train", type=int, help="training samples (full default 10000)")
    parser.add_argument("--n-val", type=int, help="validation samples (full default 500)")
    parser.add_argument("--n-test", type=int, help="in-distribution test samples (full default 1000)")
    parser.add_argument("--n-ood", type=int, help="samples per out-of-distribution set (full default 1000)")
    parser.add_argument("--members", type=int, help="ensemble size (full default 5)")
    parser.add_argument("--epochs", type=int, help="epochs per member (full default 40)")
    parser.add_argument("--batch-size", type=int, help="training batch size (full default 32)")
    parser.add_argument("--width", type=int, help="FNO channels (full default 32)")
    parser.add_argument("--modes", type=int, help="Fourier modes kept per axis (full default 12)")
    parser.add_argument("--layers", type=int, help="Fourier layers (full default 4)")
    parser.add_argument("--padding", type=int, help="FNO padding in cells (default grid // 8)")
    parser.add_argument("--lr", type=float, help="starting learning rate (full default 0.001)")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="batch size for prediction")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="worker processes for data generation (default: all CPU cores)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--amp", action="store_true", help="mixed precision training (GPU only)")
    args = parser.parse_args(argv)

    config = vars(args).copy()
    config["mode"] = "smoke" if config.pop("smoke") else "full"
    config.pop("full")
    for key, value in MODE_DEFAULTS[config["mode"]].items():
        if config[key] is None:
            config[key] = value
    if config["padding"] is None:
        config["padding"] = config["grid"] // 8
    if config["members"] < 2:
        parser.error("an ensemble needs at least 2 members")
    return config


def hardware_summary(device):
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if device.type == "cuda":
        info["device"] = f"cuda ({torch.cuda.get_device_name(device)})"
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 2**30, 1)
    return info


def verify_solver(log):
    """Re-run the two solver checks so the report carries its own evidence."""
    study = convergence_study((16, 32, 64, 128))
    n = 64
    exact = series_solution_constant(n)
    error = float(np.linalg.norm(solve_darcy(np.ones((n, n))) - exact) / np.linalg.norm(exact))
    log(f"[solver] manufactured-solution orders {[round(o, 3) for o in study['observed_orders']]}; "
        f"series check error {error:.2e}")
    return {**study, "series_check_grid": n, "series_check_relative_l2_error": error}


def dataset_specs(config):
    specs = [
        DatasetSpec("train", IN_DISTRIBUTION, config["n_train"], DATASET_SEEDS["train"]),
        DatasetSpec("val", IN_DISTRIBUTION, config["n_val"], DATASET_SEEDS["val"]),
        DatasetSpec("test_in_distribution", IN_DISTRIBUTION, config["n_test"],
                    DATASET_SEEDS["test_in_distribution"]),
    ]
    for family in OUT_OF_DISTRIBUTION:
        name = "test_" + family.name
        specs.append(DatasetSpec(name, family, config["n_ood"], DATASET_SEEDS[name]))
    return specs


def load_checkpoint(path, signature, model_config, device):
    """Return (model, history, seconds) from a matching checkpoint, otherwise None."""
    if not path.exists():
        return None
    stored = torch.load(path, map_location=device)
    if stored.get("signature") != signature:
        return None
    model = FNO2d(**model_config).to(device)
    try:
        model.load_state_dict(stored["state"])
    except RuntimeError:        # saved by a different version of the model code
        return None
    return model, stored["history"], stored["seconds"]


def train_or_load_members(config, datasets, normalizer, device, out_dir, log):
    """Train every ensemble member, or load it if a matching checkpoint exists."""
    model_config = {key: config[key] for key in ("width", "modes", "layers", "padding")}
    training_keys = ("mode", "grid", "n_train", "epochs", "batch_size", "lr", "amp")
    checkpoint_dir = out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_a = torch.from_numpy(datasets["train"]["a"]).to(device)
    train_u = torch.from_numpy(datasets["train"]["u"]).to(device)
    val_a = torch.from_numpy(datasets["val"]["a"]).to(device)
    val_u = torch.from_numpy(datasets["val"]["u"]).to(device)

    models, histories, seconds = [], [], []
    for k in range(config["members"]):
        seed = MEMBER_BASE_SEED + k
        signature = {**model_config, **{key: config[key] for key in training_keys},
                     "seed": seed, "train_seed": DATASET_SEEDS["train"]}
        path = checkpoint_dir / f"member_{k}.pt"
        loaded = load_checkpoint(path, signature, model_config, device)
        if loaded is not None:
            model, history, elapsed = loaded
            log(f"[train] member {k + 1}/{config['members']} loaded from {path}")
        else:
            log(f"[train] member {k + 1}/{config['members']} (seed {seed}) on {device}")
            start = time.perf_counter()
            model, history = train_member(
                model_config, train_a, train_u, val_a, val_u, normalizer,
                epochs=config["epochs"], batch_size=config["batch_size"], learning_rate=config["lr"],
                seed=seed, use_amp=config["amp"], log=log, tag=f"member {k + 1}/{config['members']}")
            elapsed = time.perf_counter() - start
            torch.save({"state": model.state_dict(), "history": history, "seconds": elapsed,
                        "signature": signature}, path)
            log(f"[train] member {k + 1} done in {elapsed:.1f}s, saved {path}")
        models.append(model)
        histories.append(history)
        seconds.append(elapsed)
    return models, histories, seconds


def evaluate_test_set(a, u, train_u, models, normalizer, device, config):
    """Errors, uncertainty and one example for a single test set."""
    output = predict_ensemble(models, normalizer, a, device, config["eval_batch_size"], keep_members=True)
    member_errors = np.stack([metrics.relative_l2_error(member, u) for member in output["members"]])
    errors = metrics.relative_l2_error(output["mean"], u)
    accuracy = {
        "single_member": metrics.summarize(member_errors[0]),
        "ensemble_mean": metrics.summarize(errors),
        "baseline_uniform_rock": metrics.summarize(
            metrics.relative_l2_error(uniform_rock_baseline(a), u)),
        "baseline_mean_solution": metrics.summarize(
            metrics.relative_l2_error(mean_solution_baseline(train_u, len(u)), u)),
        "every_member_mean": [float(e.mean()) for e in member_errors],
    }
    typical = int(np.argsort(errors)[len(errors) // 2])     # the median-error case
    example = {"a": a[typical], "truth": u[typical], "mean": output["mean"][typical],
               "spread": output["members"][:, typical].std(axis=0, ddof=1),
               "error": float(errors[typical])}
    return accuracy, errors, output["uncertainty"], example


def build_populations(per_set):
    """The three groups of test cases on which selective prediction is judged.

    in_distribution         only cases from the training family
    all_sets_pooled         every test set together (three quarters are unseen families)
    mostly_familiar_stream  every in-distribution case plus the first few cases of each
                            unseen family, so that unseen cases are UNSEEN_SHARE of the
                            stream: the situation a deployed surrogate is most likely in
    """
    def join(pieces):
        return {key: np.concatenate([piece[key] for piece in pieces])
                for key in ("errors", "uncertainty")}

    in_dist = per_set["in_distribution"]
    unseen = [values for name, values in per_set.items() if name.startswith("ood_")]
    per_family = max(1, round(len(in_dist["errors"]) * UNSEEN_SHARE / (1 - UNSEEN_SHARE) / len(unseen)))
    few_unseen = [{key: values[key][:per_family] for key in ("errors", "uncertainty")}
                  for values in unseen]
    return {
        "in_distribution": join([in_dist]),
        "all_sets_pooled": join([in_dist] + unseen),
        "mostly_familiar_stream": join([in_dist] + few_unseen),
    }


def run(config):
    run_start = time.perf_counter()

    def log(message):
        print(f"[{time.perf_counter() - run_start:8.1f}s] {message}", flush=True)

    out_dir = Path(config["out"])
    metrics_path = out_dir / "metrics.json"
    if config["mode"] == "smoke" and metrics_path.exists():
        if json.loads(metrics_path.read_text())["mode"] == "full":
            raise SystemExit(f"{out_dir} holds full-run results; pass a different --out for the smoke run")
    out_dir.mkdir(parents=True, exist_ok=True)

    if config["device"] == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(config["device"])
    config["amp"] = bool(config["amp"] and device.type == "cuda")
    hardware = hardware_summary(device)
    log(f"[setup] mode {config['mode']}, device {hardware['device']}, torch {hardware['torch']}")
    log(f"[setup] config {json.dumps(config)}")

    solver_verification = verify_solver(log)

    # ---- data -------------------------------------------------------------
    specs = dataset_specs(config)
    data_start = time.perf_counter()
    datasets = build_datasets(specs, config["grid"], config["data"], config["workers"], log)
    data_stage_seconds = time.perf_counter() - data_start
    train = datasets["train"]
    test_names = [spec.name for spec in specs if spec.name.startswith("test_")]
    shared = {name: count_shared_samples(train["a"], datasets[name]["a"])
              for name in ["val"] + test_names}
    if any(shared.values()):
        raise RuntimeError(f"training samples also appear in other datasets: {shared}")
    log("[data] leakage check passed: no training field appears in any other dataset")

    timed_fields = datasets["test_in_distribution"]["a"][:SOLVER_SAMPLES_TIMED]
    solver_seconds = time_solver_single_core(timed_fields)
    log(f"[speed] exact solver: {solver_seconds:.4e} s per sample on one core "
        f"({len(timed_fields)} samples timed)")

    # ---- training ---------------------------------------------------------
    normalizer = Normalizer.fit(train["a"], train["u"])     # training data only
    log(f"[train] normalisation from the training set: {normalizer}")
    models, histories, training_seconds = train_or_load_members(
        config, datasets, normalizer, device, out_dir, log)

    # ---- evaluation -------------------------------------------------------
    evaluation_start = time.perf_counter()
    accuracy, per_set, examples = {}, {}, []
    for name in test_names:
        short = name.removeprefix("test_")
        accuracy[short], errors, uncertainty, example = evaluate_test_set(
            datasets[name]["a"], datasets[name]["u"], train["u"], models, normalizer, device, config)
        per_set[short] = {"errors": errors, "uncertainty": uncertainty}
        examples.append({"name": short, **example})
        log(f"[eval] {short}: ensemble mean error {accuracy[short]['ensemble_mean']['mean']:.4f}, "
            f"one member {accuracy[short]['single_member']['mean']:.4f}, "
            f"uniform-rock baseline {accuracy[short]['baseline_uniform_rock']['mean']:.4f}")

    test_a = datasets["test_in_distribution"]["a"]
    single_seconds = time_surrogate(models[:1], normalizer, test_a, device, config["eval_batch_size"])
    ensemble_seconds = time_surrogate(models, normalizer, test_a, device, config["eval_batch_size"])
    log(f"[speed] surrogate on {hardware['device']}: one member {single_seconds:.4e} s per sample, "
        f"ensemble {ensemble_seconds:.4e} s per sample")

    in_dist = per_set["in_distribution"]
    populations = build_populations(per_set)
    groups = dict(per_set)                      # the four test sets, then the two pools
    groups["all_sets_pooled"] = populations["all_sets_pooled"]
    groups["mostly_familiar_stream"] = populations["mostly_familiar_stream"]
    uncertainty_metrics = {}
    for name, values in groups.items():
        values["spearman"] = metrics.spearman_correlation(values["uncertainty"], values["errors"])
        uncertainty_metrics[name] = {
            "cases": len(values["errors"]),
            "spearman": values["spearman"],
            "worst10_in_most_uncertain10": metrics.worst_case_capture(
                values["errors"], values["uncertainty"], 0.10),
            "mean_uncertainty": float(values["uncertainty"].mean()),
        }
        if name.startswith("ood_"):
            uncertainty_metrics[name]["auroc_vs_in_distribution"] = metrics.auroc(
                in_dist["uncertainty"], values["uncertainty"])
    all_unseen = np.concatenate([v["uncertainty"] for name, v in per_set.items() if name.startswith("ood_")])
    uncertainty_metrics["all_sets_pooled"]["auroc_vs_in_distribution"] = metrics.auroc(
        in_dist["uncertainty"], all_unseen)

    selective = {name: metrics.selective_prediction(values["errors"], values["uncertainty"],
                                                    DEFER_FRACTIONS, solver_seconds, ensemble_seconds)
                 for name, values in populations.items()}

    # ---- collect everything ------------------------------------------------
    cached = [spec.name for spec in specs if datasets[spec.name]["from_cache"]]
    results = {
        "mode": config["mode"],
        "config": config,
        "seeds": {"datasets": DATASET_SEEDS,
                  "members": [MEMBER_BASE_SEED + k for k in range(config["members"])]},
        "hardware": hardware,
        "parameters_per_member": sum(p.numel() for p in models[0].parameters()),
        "normalizer": vars(normalizer),
        "solver_verification": solver_verification,
        "leakage_check_shared_samples": shared,
        "accuracy": accuracy,
        "uncertainty": uncertainty_metrics,
        "selective_prediction": selective,
        "unseen_share_in_mostly_familiar_stream": UNSEEN_SHARE,
        "timing": {
            "solver_seconds_per_sample": solver_seconds,
            "solver_samples_timed": len(timed_fields),
            "surrogate_single_seconds_per_sample": single_seconds,
            "surrogate_ensemble_seconds_per_sample": ensemble_seconds,
            "speedup_single_member": solver_seconds / single_seconds,
            "speedup_ensemble": solver_seconds / ensemble_seconds,
            "generation_seconds": {spec.name: datasets[spec.name]["generation_seconds"] for spec in specs},
            "generation_workers": {spec.name: datasets[spec.name]["generation_workers"] for spec in specs},
            "generation_seconds_total": sum(datasets[spec.name]["generation_seconds"] for spec in specs),
            "generation_note": ("all datasets generated in this run" if not cached else
                                f"{len(cached)} of {len(specs)} datasets were loaded from cache; "
                                "their times are from the run that made them"),
            "data_stage_seconds_this_run": data_stage_seconds,
            "training_seconds_per_member": training_seconds,
            "training_seconds_total": sum(training_seconds),
            "training_history": histories,
            "evaluation_seconds": time.perf_counter() - evaluation_start,
        },
    }
    if device.type == "cuda":
        results["hardware"]["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    results["timing"]["total_seconds"] = time.perf_counter() - run_start

    # ---- report first, figures last (so a plotting problem cannot lose the numbers)
    metrics_path.write_text(json.dumps(results, indent=2))
    write_results_markdown(results, out_dir / "RESULTS.md")
    np.savez(out_dir / "per_sample.npz",
             **{f"{name}_{key}": values[key] for name, values in per_set.items()
                for key in ("errors", "uncertainty")})
    log(f"[done] wrote {metrics_path}, {out_dir / 'RESULTS.md'} and per_sample.npz")

    note = "  [smoke-scale run, not a result]" if config["mode"] == "smoke" else ""
    plots.plot_examples(examples, out_dir / "fig_examples.png", note)
    plots.plot_uncertainty_vs_error(per_set, out_dir / "fig_uncertainty_vs_error.png", note)
    plots.plot_selective_prediction(
        {"in-distribution test set": populations["in_distribution"],
         f"mostly familiar: {100 * UNSEEN_SHARE:.0f}% unseen families": populations["mostly_familiar_stream"],
         "all test sets pooled": populations["all_sets_pooled"]},
        solver_seconds, ensemble_seconds, out_dir / "fig_selective_prediction.png", note)
    plots.plot_training(histories, out_dir / "fig_training.png", note)
    log(f"[done] wrote 4 figures to {out_dir}")
    return results


def main(argv=None):
    run(parse_arguments(argv))
