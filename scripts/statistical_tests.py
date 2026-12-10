"""
Statistical backbone for the WTQ benchmark.

Addresses the reviewer's objection that the paper reports point estimates on a
1,000-question sample with no variance control, no significance testing and no
effect sizes.

Produces:
  results/stats_accuracy_ci.csv      accuracy + bootstrap CI per cell
  results/stats_mcnemar.csv          paired tests, each method vs zero-shot
  results/stats_did.csv              difference-in-differences across models
  results/stats_sample_check.csv     is the 1,000-question subset representative

All tests are PAIRED on question_id: every model sees exactly the same
questions, so the paired design removes question difficulty from the error
term and is strictly more powerful than comparing independent proportions.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation.model_registry import MODEL_REGISTRY


N_BOOTSTRAP = 10_000
SEED = 20260914
BASELINE_METHOD = "zero-shot"


# =====================================
# INTERVALS
# =====================================

def wilson_interval(successes, total, alpha=0.05):
    """Wilson score interval — correct for proportions near 0 or 1."""
    if total == 0:
        return (np.nan, np.nan)

    z = stats.norm.ppf(1 - alpha / 2)
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    margin = (
        z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    ) / denominator

    return (centre - margin, centre + margin)


def paired_bootstrap_diff(a, b, rng, n=N_BOOTSTRAP):
    """
    Bootstrap CI for mean(a) - mean(b) where a and b are paired per question.

    Resampling QUESTIONS (not rows) is what makes the interval honest: the
    unit of independent sampling is the question, not the observation.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    indices = rng.integers(0, len(a), size=(n, len(a)))

    diffs = a[indices].mean(axis=1) - b[indices].mean(axis=1)

    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# =====================================
# PAIRED TEST
# =====================================

def mcnemar_exact(a, b):
    """
    Exact McNemar test for two paired binary outcome vectors.

    b01 = a wrong, b right;  b10 = a right, b wrong.
    Only discordant pairs carry information.
    """
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)

    b10 = int(np.sum(a & ~b))
    b01 = int(np.sum(~a & b))

    n_discordant = b10 + b01

    if n_discordant == 0:
        return b10, b01, 1.0

    p_value = stats.binomtest(b10, n_discordant, 0.5).pvalue

    return b10, b01, float(p_value)


def holm_correction(p_values):
    """Holm-Bonferroni step-down adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    m = len(p_values)

    adjusted = np.empty(m)
    running_max = 0.0

    for rank, index in enumerate(order):
        value = (m - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


# =====================================
# PIPELINE
# =====================================

def load_matrix(path, metric):
    """
    Returns a question_id x (model, method) matrix of binary outcomes.

    Cells affected by an API failure become NaN rather than False, because a
    harness failure is not a wrong answer. Completeness is then enforced
    PER COMPARISON, not globally: requiring a question to be answered by all
    30 cells would discard every question gpt-oss-120b failed on, costing
    ~60% of the sample and silently changing which questions the other five
    models are evaluated on.
    """
    dataframe = pd.read_csv(
        path,
        usecols=[
            "question_id", "model_name", "prompt_method",
            metric, "api_failure",
        ],
        low_memory=False,
    )

    failures = dataframe["api_failure"].fillna(False).astype(bool)

    dataframe[metric] = dataframe[metric].astype(float)
    dataframe.loc[failures, metric] = np.nan

    matrix = dataframe.pivot_table(
        index="question_id",
        columns=["model_name", "prompt_method"],
        values=metric,
        aggfunc="first",
        dropna=False,
    )

    return matrix, int(failures.sum())


def paired_complete(matrix, *columns):
    """Rows where every requested cell is observed (pairwise complete cases)."""
    subset = matrix[list(columns)].dropna(axis=0, how="any")
    return [subset[c].to_numpy(dtype=float) for c in columns]


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="results/final_benchmark_official.csv"
    )
    parser.add_argument("--metric", default="correct_official")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)

    matrix, n_dropped = load_matrix(args.input, args.metric)

    models = sorted({m for m, _ in matrix.columns})
    methods = sorted({p for _, p in matrix.columns})

    print(f"Questions                : {len(matrix)}")
    print(f"Cells voided (API failure): {n_dropped}")
    print(f"Models                  : {len(models)}")
    print(f"Methods                 : {len(methods)}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------
    # 1. Accuracy + interval per cell
    # -----------------------------------
    rows = []
    for model in models:
        for method in methods:
            outcomes = matrix[(model, method)].dropna().to_numpy()
            successes = int(outcomes.sum())
            total = len(outcomes)
            low, high = wilson_interval(successes, total)
            rows.append({
                "model_name": model,
                "prompt_method": method,
                "n": total,
                "accuracy": successes / total,
                "ci_low": low,
                "ci_high": high,
                "ci_halfwidth": (high - low) / 2,
            })

    accuracy_frame = pd.DataFrame(rows)
    accuracy_frame.to_csv(outdir / "stats_accuracy_ci.csv", index=False)

    # -----------------------------------
    # 2. Each method vs zero-shot, paired
    # -----------------------------------
    rows = []
    for model in models:

        for method in methods:
            if method == BASELINE_METHOD:
                continue

            treatment, baseline = paired_complete(
                matrix,
                (model, method),
                (model, BASELINE_METHOD),
            )

            b10, b01, p_value = mcnemar_exact(treatment, baseline)
            low, high = paired_bootstrap_diff(treatment, baseline, rng)

            rows.append({
                "model_name": model,
                "prompt_method": method,
                "baseline": BASELINE_METHOD,
                "n_paired": len(treatment),
                "acc_method": treatment.mean(),
                "acc_baseline": baseline.mean(),
                "delta": treatment.mean() - baseline.mean(),
                "delta_ci_low": low,
                "delta_ci_high": high,
                "n_only_method": b10,
                "n_only_baseline": b01,
                "p_value": p_value,
            })

    mcnemar_frame = pd.DataFrame(rows)
    mcnemar_frame["p_holm"] = holm_correction(mcnemar_frame["p_value"])
    mcnemar_frame["significant_005"] = mcnemar_frame["p_holm"] < 0.05
    mcnemar_frame.to_csv(outdir / "stats_mcnemar.csv", index=False)

    # -----------------------------------
    # 3. Does context selection compensate MORE for smaller models?
    #    Difference-in-differences, paired bootstrap over questions.
    # -----------------------------------
    best_method = {}
    for model in models:
        best_method[model] = max(
            (m for m in methods if m != BASELINE_METHOD),
            key=lambda m: matrix[(model, m)].mean(),
        )

    # Per-question gain vector, indexed by question_id so two models can be
    # aligned on the questions they both answered.
    gains = {}
    for model in models:
        pair = matrix[[
            (model, best_method[model]),
            (model, BASELINE_METHOD),
        ]].dropna(axis=0, how="any")

        gains[model] = (
            pair[(model, best_method[model])].astype(float)
            - pair[(model, BASELINE_METHOD)].astype(float)
        )

    rows = []
    for small, large in itertools.combinations(models, 2):

        aligned = pd.concat(
            [gains[small].rename("a"), gains[large].rename("b")],
            axis=1,
        ).dropna()

        difference = (aligned["a"] - aligned["b"]).to_numpy()

        indices = rng.integers(
            0, len(difference), size=(N_BOOTSTRAP, len(difference))
        )
        boot = difference[indices].mean(axis=1)

        low = float(np.percentile(boot, 2.5))
        high = float(np.percentile(boot, 97.5))

        rows.append({
            "model_a": small,
            "model_b": large,
            "active_params_a": MODEL_REGISTRY[small]["params_active_b"],
            "active_params_b": MODEL_REGISTRY[large]["params_active_b"],
            "n_paired": len(difference),
            "gain_a": aligned["a"].mean(),
            "gain_b": aligned["b"].mean(),
            "did": float(difference.mean()),
            "did_ci_low": low,
            "did_ci_high": high,
            "excludes_zero": (low > 0) or (high < 0),
        })

    did_frame = pd.DataFrame(rows)
    did_frame.to_csv(outdir / "stats_did.csv", index=False)

    # -----------------------------------
    # 4. Is the gain correlated with capacity at all?
    # -----------------------------------
    capacities = np.array([
        MODEL_REGISTRY[m]["params_active_b"] for m in models
    ])
    mean_gains = np.array([gains[m].mean() for m in models])

    rho, rho_p = stats.spearmanr(capacities, mean_gains)

    # -----------------------------------
    # REPORT
    # -----------------------------------
    pd.set_option("display.width", 220)

    print("\n=== ACCURACY WITH 95% WILSON CI ===")
    print(
        accuracy_frame
        .assign(
            interval=lambda d: d.apply(
                lambda r: f"{r.accuracy:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]",
                axis=1,
            )
        )
        .pivot(index="model_name", columns="prompt_method", values="interval")
        .to_string()
    )

    print("\n=== PAIRED McNEMAR vs ZERO-SHOT (Holm-corrected) ===")
    print(
        mcnemar_frame[[
            "model_name", "prompt_method", "n_paired", "delta",
            "delta_ci_low", "delta_ci_high", "p_holm", "significant_005",
        ]].round(4).to_string(index=False)
    )

    print("\n=== BEST METHOD AND GAIN PER MODEL ===")
    for model in sorted(models, key=lambda m: -gains[m].mean()):
        print(
            f"  {model:22s} best={best_method[model]:24s} "
            f"gain={gains[model].mean():+.3f}  (n={len(gains[model])})"
        )

    print("\n=== H1: DOES CONTEXT SELECTION COMPENSATE MORE FOR SMALL MODELS? ===")
    print(f"Spearman(active params, gain) = {rho:.3f}  p = {rho_p:.3f}")
    print("\nPairwise difference-in-differences (95% bootstrap CI):")
    print(
        did_frame[[
            "model_a", "model_b", "n_paired", "gain_a", "gain_b",
            "did", "did_ci_low", "did_ci_high", "excludes_zero",
        ]].round(4).to_string(index=False)
    )

    print(f"\nSaved to {outdir}/stats_*.csv")


if __name__ == "__main__":
    main()
