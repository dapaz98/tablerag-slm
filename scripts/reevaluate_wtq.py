"""
Re-evaluate an existing WTQ benchmark CSV using the OFFICIAL WikiTableQuestions
metric, without re-running any model.

Two problems in the original pipeline are corrected here:

1. Correctness was `str(result.iloc[0, 0]) == str(gold)`. That compares only
   the FIRST CELL of the result set as a raw string, so "3.0" != "3",
   "8,754" != "8754", and multi-value gold answers ("a|b") were unreachable.
   Here the full result set is compared as a SET of values using the official
   denotation matching (src/evaluation/wtq_evaluator.py).

2. Rows where the model returned NOTHING (empty generation, e.g. a reasoning
   model whose max_tokens budget was consumed before emitting content) were
   recorded as `correct=False`, silently penalising the model for a harness
   failure. They are flagged as `api_failure` and reported separately.

The generated SQL is re-executed against the database in READ-ONLY mode.

Usage:
    python -m scripts.reevaluate_wtq
    python -m scripts.reevaluate_wtq --input results/final_benchmark.csv
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from src.evaluation.wtq_evaluator import (
    load_target_values,
    is_correct_official,
)


# The empty-SQL signature: pandas.read_sql_query("") raises exactly this.
EMPTY_SQL_ERROR = "'NoneType' object is not iterable"

MAX_CELLS = 200  # result sets larger than this are never a WTQ answer


def open_readonly(database_path):
    """Open the SQLite database read-only so re-execution cannot mutate it."""
    uri = f"file:{Path(database_path).resolve()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def execute_and_flatten(connection, sql):
    """
    Execute a generated query and flatten the result set into a list of values.

    Returns:
        (values, error) where values is None when execution failed.
    """
    if sql is None or not str(sql).strip():
        return None, "empty_sql"

    try:
        cursor = connection.execute(str(sql))
        rows = cursor.fetchmany(MAX_CELLS + 1)
    except Exception as exc:
        return None, str(exc)

    if len(rows) > MAX_CELLS:
        return None, "result_too_large"

    values = [cell for row in rows for cell in row]

    return values, None


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/final_benchmark.csv",
    )
    parser.add_argument(
        "--output",
        default="results/final_benchmark_official.csv",
    )
    parser.add_argument(
        "--summary",
        default="results/summary_wtq_official.csv",
    )
    parser.add_argument(
        "--database",
        default="data/databases/wikitablequestions.db",
    )
    parser.add_argument(
        "--tagged-dir",
        default="data/raw/WikiTableQuestions/tagged/data",
    )
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    dataframe = pd.read_csv(args.input, low_memory=False)
    print(f"  {len(dataframe)} rows")

    print("Loading official gold denotations ...")
    target_values_map = load_target_values(args.tagged_dir)

    missing = set(dataframe["question_id"]) - set(target_values_map)
    if missing:
        print(f"  WARNING: {len(missing)} question ids not in tagged data")

    connection = open_readonly(args.database)

    # Re-executing the same SQL 6x5 times is wasteful: cache by query string.
    execution_cache = {}

    correct_official = []
    api_failure = []
    predicted_items_column = []
    execution_ok = []

    for position, row in enumerate(dataframe.itertuples(index=False), start=1):

        if position % 5000 == 0:
            print(f"  {position}/{len(dataframe)}")

        sql = getattr(row, "generated_sql")

        empty_generation = (
            pd.isna(sql)
            or not str(sql).strip()
            or getattr(row, "execution_error") == EMPTY_SQL_ERROR
        )

        api_failure.append(bool(empty_generation))

        if empty_generation:
            correct_official.append(False)
            predicted_items_column.append(None)
            execution_ok.append(False)
            continue

        key = str(sql)

        if key not in execution_cache:
            execution_cache[key] = execute_and_flatten(connection, key)

        values, error = execution_cache[key]

        execution_ok.append(error is None)
        predicted_items_column.append(
            None if values is None else str(values)
        )

        target_values = target_values_map.get(getattr(row, "question_id"))

        if target_values is None or values is None:
            correct_official.append(False)
            continue

        correct_official.append(
            is_correct_official(target_values, values)
        )

    connection.close()

    dataframe["correct_official"] = correct_official
    dataframe["api_failure"] = api_failure
    dataframe["execution_ok"] = execution_ok
    dataframe["predicted_items"] = predicted_items_column

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(args.output, index=False)

    # =====================================
    # SUMMARY
    # =====================================

    valid = dataframe[~dataframe["api_failure"]]

    summary = (
        valid
        .groupby(["model_name", "prompt_method"])
        .agg(
            n_valid=("correct_official", "size"),
            accuracy_official=("correct_official", "mean"),
            execution_ok=("execution_ok", "mean"),
            latency_seconds=("latency_seconds", "mean"),
        )
        .reset_index()
    )

    api_failures = (
        dataframe
        .groupby(["model_name", "prompt_method"])["api_failure"]
        .agg(n_total="size", n_api_failure="sum")
        .reset_index()
    )

    summary = summary.merge(
        api_failures, on=["model_name", "prompt_method"], how="left"
    )

    old = (
        dataframe
        .groupby(["model_name", "prompt_method"])["correct"]
        .mean()
        .reset_index()
        .rename(columns={"correct": "accuracy_old_metric"})
    )

    summary = summary.merge(
        old, on=["model_name", "prompt_method"], how="left"
    )

    summary["delta"] = (
        summary["accuracy_official"] - summary["accuracy_old_metric"]
    )

    summary.to_csv(args.summary, index=False)

    pd.set_option("display.width", 220)

    print("\n======================")
    print("OFFICIAL WTQ ACCURACY")
    print("======================")
    print(summary.to_string(index=False))

    print("\n======================")
    print("BY MODEL")
    print("======================")

    by_model = (
        summary
        .groupby("model_name")
        .agg(
            accuracy_official=("accuracy_official", "mean"),
            accuracy_old_metric=("accuracy_old_metric", "mean"),
            n_api_failure=("n_api_failure", "sum"),
            n_total=("n_total", "sum"),
        )
        .reset_index()
        .sort_values("accuracy_official", ascending=False)
    )

    by_model["api_failure_rate"] = (
        by_model["n_api_failure"] / by_model["n_total"]
    )

    print(by_model.to_string(index=False))

    print(f"\nSaved: {args.output}")
    print(f"Saved: {args.summary}")


if __name__ == "__main__":
    main()
