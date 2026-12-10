"""Is the free execution signal predictive enough to drive a serving policy?

For executable output, several signals are available at serving time WITHOUT
gold labels: did it emit SQL, did it execute, did it return rows. If those
signals separate correct from incorrect answers, an inference system can spend
cheaply by default and escalate only the flagged requests.

This script asks three questions of the existing 30k runs:
  1. How well do the free signals predict true correctness?
  2. If a cheap model's flagged requests are escalated to an expensive model,
     what accuracy is reached, and at what fraction of the expensive cost?
  3. Does the escalation beat spending the same budget at random?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DF = "results/final_benchmark_official.csv"
FREE = ["sql_generated", "execution_ok", "has_result"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DF, low_memory=False)
    df = df[df.api_failure != True]  # noqa: E712 - excluded, not a model property
    for col in FREE + ["correct_official"]:
        df[col] = df[col].astype(str).str.lower().isin(["true", "1", "1.0"])
    return df


def signal_quality(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, grp in df.groupby("model_name"):
        passes = grp[FREE].all(axis=1)
        acc = grp.correct_official.mean()
        rows.append(dict(
            model=model, n=len(grp), accuracy=round(acc, 3),
            frac_passing_free_check=round(passes.mean(), 3),
            acc_if_passes=round(grp.correct_official[passes].mean(), 3),
            acc_if_flagged=round(grp.correct_official[~passes].mean(), 3)
            if (~passes).any() else float("nan"),
            precision_gain=round(grp.correct_official[passes].mean() - acc, 3),
        ))
    return pd.DataFrame(rows).sort_values("accuracy")


def cascade(df: pd.DataFrame, cheap: str, strong: str) -> pd.DataFrame:
    """Serve with `cheap`; escalate flagged requests to `strong`."""
    key = ["question_id", "prompt_method"]
    c = df[df.model_name == cheap].set_index(key)
    s = df[df.model_name == strong].set_index(key)
    shared = c.index.intersection(s.index)
    c, s = c.loc[shared], s.loc[shared]

    flagged = ~c[FREE].all(axis=1)
    escalated = float(flagged.mean())

    cascade_correct = np.where(flagged, s.correct_official, c.correct_official)

    # Control: escalate the same number of requests, chosen at random.
    rng = np.random.default_rng(0)
    random_acc = []
    for _ in range(200):
        pick = rng.random(len(c)) < escalated
        random_acc.append(np.where(pick, s.correct_official, c.correct_official).mean())

    return pd.DataFrame([dict(
        cheap=cheap, strong=strong, n=len(shared),
        acc_cheap_only=round(c.correct_official.mean(), 3),
        acc_strong_only=round(s.correct_official.mean(), 3),
        acc_cascade=round(cascade_correct.mean(), 3),
        frac_escalated=round(escalated, 3),
        acc_random_escalation=round(float(np.mean(random_acc)), 3),
        gain_over_random=round(cascade_correct.mean() - float(np.mean(random_acc)), 3),
    )])


def main() -> None:
    df = load()
    print("=== 1. Do the free signals separate correct from incorrect? ===\n")
    q = signal_quality(df)
    print(q.to_string(index=False))

    print("\n\n=== 2/3. Cascade: cheap model, escalate only flagged requests ===\n")
    order = q.sort_values("accuracy")["model"].tolist()
    strong = order[-1]
    out = pd.concat([cascade(df, cheap, strong) for cheap in order[:-1]])
    print(out.to_string(index=False))
    out.to_csv("results/cascade_simulation.csv", index=False)


if __name__ == "__main__":
    main()
