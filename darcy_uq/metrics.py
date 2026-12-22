"""Metric functions. Plain numpy in, plain Python numbers out."""

import numpy as np
from scipy import stats


def relative_l2_error(prediction, truth):
    """Per-sample relative L2 error for arrays of shape (count, n, n)."""
    count = len(truth)
    difference = np.linalg.norm((prediction - truth).reshape(count, -1), axis=1)
    return difference / np.linalg.norm(truth.reshape(count, -1), axis=1)


def summarize(errors):
    """Mean and median of a list of per-sample errors."""
    return {"mean": float(np.mean(errors)), "median": float(np.median(errors))}


def spearman_correlation(uncertainty, errors):
    """Rank correlation between uncertainty and error (1 = same ordering)."""
    return float(stats.spearmanr(uncertainty, errors).statistic)


def worst_case_capture(errors, uncertainty, fraction=0.1):
    """Share of the worst `fraction` of errors that are also in the most
    uncertain `fraction` of cases. Random guessing would give about `fraction`.
    """
    k = max(1, int(round(fraction * len(errors))))
    worst = set(np.argsort(errors)[-k:].tolist())
    most_uncertain = set(np.argsort(uncertainty)[-k:].tolist())
    return len(worst & most_uncertain) / k


def auroc(negative_scores, positive_scores):
    """Area under the ROC curve for telling positives from negatives by score.

    Equals the probability that a random positive has a higher score than a
    random negative (ties count half). 0.5 = chance, 1.0 = perfect.
    """
    negative_scores = np.asarray(negative_scores)
    positive_scores = np.asarray(positive_scores)
    ranks = stats.rankdata(np.concatenate([negative_scores, positive_scores]))
    n_neg, n_pos = len(negative_scores), len(positive_scores)
    positive_rank_sum = ranks[n_neg:].sum()
    return float((positive_rank_sum - n_pos * (n_pos + 1) / 2) / (n_neg * n_pos))


def selective_prediction(errors, uncertainty, fractions, solver_seconds, surrogate_seconds):
    """What happens if the most uncertain cases are handed back to the exact solver.

    A deferred case gets the solver's answer, so its error is zero and its cost is
    one surrogate call (needed to know the uncertainty) plus one solve.

    For each deferral fraction, returns:
      hybrid_mean_error          mean error over ALL cases, deferring by uncertainty
      retained_mean_error        mean error over the cases the surrogate keeps
      random_hybrid_mean_error   expected mean error over all cases if the same
                                 number of cases were deferred at random
                                 (exactly (1 - fraction) * mean error)
      oracle_hybrid_mean_error   best possible: deferring the truly worst cases
      seconds_per_sample         average cost of the hybrid
      speedup_vs_solver          solver cost / hybrid cost
    """
    errors = np.asarray(errors, dtype=np.float64)
    count = len(errors)
    by_uncertainty = np.argsort(uncertainty)   # most certain first
    by_error = np.argsort(errors)              # smallest error first
    rows = []
    for fraction in fractions:
        deferred = int(round(fraction * count))
        kept = count - deferred
        kept_errors = errors[by_uncertainty[:kept]]
        seconds = surrogate_seconds + (deferred / count) * solver_seconds
        rows.append({
            "defer_fraction": float(fraction),
            "deferred_cases": deferred,
            "hybrid_mean_error": float(kept_errors.sum() / count),
            "retained_mean_error": float(kept_errors.mean()) if kept else 0.0,
            "random_hybrid_mean_error": float(errors.mean() * kept / count),
            "oracle_hybrid_mean_error": float(errors[by_error[:kept]].sum() / count),
            "seconds_per_sample": float(seconds),
            "speedup_vs_solver": float(solver_seconds / seconds),
        })
    return rows
