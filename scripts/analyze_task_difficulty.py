"""
Decomposes TableQA performance by WHAT the question demands and WHERE the
model breaks, instead of reporting a single accuracy number.

Answers the reviewer's objection that the paper notices schema noise but never
shows which aspects of table reasoning are hard for small local models.

Produces:
  results/taxonomy_validation.csv    lexical classifier vs gold lambda-DCS
  results/difficulty_by_operation.csv
  results/difficulty_by_table.csv
  results/failure_modes.csv
"""

import argparse
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.model_registry import MODEL_REGISTRY
from src.evaluation.task_taxonomy import (
    classify_operation,
    classify_formula,
    classify_failure,
)


ANNOTATED = "data/raw/WikiTableQuestions/data/annotated-all.examples"


def load_gold_formulas(path=ANNOTATED):
    """
    Parse the annotated WTQ file BLOCK BY BLOCK.

    Only a minority of examples carry a targetFormula. A regex scanned over
    the whole file pairs an id with the formula of a LATER example whenever
    the current one has none, silently producing garbage alignments.
    """
    text = Path(path).read_text()

    formulas = {}

    for block in re.split(r"#{10,} ex \d+ #{10,}", text):

        id_match = re.search(r"\(id (\S+?)\)", block)
        formula_match = re.search(
            r"\(targetFormula (.*?)\)\s*\n\s*(?:\(alternativeFormula|\))",
            block,
            re.DOTALL,
        )

        if id_match and formula_match:
            formulas[id_match.group(1)] = formula_match.group(1)

    return formulas


def table_properties(database_path, table_names):
    """Row count and column count for every table used in the benchmark."""
    connection = sqlite3.connect(
        f"file:{Path(database_path).resolve()}?mode=ro", uri=True
    )

    properties = {}

    for name in table_names:
        try:
            columns = connection.execute(
                f'PRAGMA table_info("{name}")'
            ).fetchall()

            rows = connection.execute(
                f'SELECT COUNT(*) FROM "{name}"'
            ).fetchone()[0]

            properties[name] = {
                "n_columns": len(columns),
                "n_rows": rows,
                "column_names": [c[1] for c in columns],
            }
        except Exception:
            properties[name] = {
                "n_columns": np.nan,
                "n_rows": np.nan,
                "column_names": [],
            }

    connection.close()

    return properties


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="results/final_benchmark_official.csv"
    )
    parser.add_argument(
        "--database", default="data/databases/wikitablequestions.db"
    )
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(args.input, low_memory=False)

    dataframe["api_failure"] = (
        dataframe["api_failure"].fillna(False).astype(bool)
    )

    # -----------------------------------
    # 1. Validate the lexical operation classifier
    # -----------------------------------
    gold_formulas = load_gold_formulas()

    questions = (
        dataframe[["question_id", "question", "table_name"]]
        .drop_duplicates("question_id")
        .set_index("question_id")
    )

    questions["operation"] = questions["question"].map(classify_operation)

    overlap = [q for q in questions.index if q in gold_formulas]

    validation = pd.DataFrame({
        "question_id": overlap,
        "question": questions.loc[overlap, "question"].to_numpy(),
        "lexical": questions.loc[overlap, "operation"].to_numpy(),
        "gold": [classify_formula(gold_formulas[q]) for q in overlap],
    })

    validation["agrees"] = validation["lexical"] == validation["gold"]
    validation.to_csv(outdir / "taxonomy_validation.csv", index=False)

    agreement = validation["agrees"].mean() if len(validation) else np.nan

    # -----------------------------------
    # 2. Table properties
    # -----------------------------------
    properties = table_properties(
        args.database, questions["table_name"].unique()
    )

    questions["n_columns"] = questions["table_name"].map(
        lambda t: properties[t]["n_columns"]
    )
    questions["n_rows"] = questions["table_name"].map(
        lambda t: properties[t]["n_rows"]
    )

    dataframe = dataframe.merge(
        questions[["operation", "n_columns", "n_rows"]],
        left_on="question_id",
        right_index=True,
        how="left",
    )

    # -----------------------------------
    # 3. Accuracy by operation, best method per model
    # -----------------------------------
    best = (
        dataframe[~dataframe["api_failure"]]
        .groupby(["model_name", "prompt_method"])["correct_official"]
        .mean()
        .reset_index()
        .sort_values("correct_official", ascending=False)
        .drop_duplicates("model_name")
        .set_index("model_name")["prompt_method"]
        .to_dict()
    )

    at_best = dataframe[
        (~dataframe["api_failure"])
        & (
            dataframe.apply(
                lambda r: best.get(r["model_name"]) == r["prompt_method"],
                axis=1,
            )
        )
    ]

    by_operation = (
        at_best
        .groupby(["model_name", "operation"])
        .agg(n=("correct_official", "size"),
             accuracy=("correct_official", "mean"))
        .reset_index()
    )

    by_operation["params_active_b"] = by_operation["model_name"].map(
        lambda m: MODEL_REGISTRY[m]["params_active_b"]
    )

    by_operation.to_csv(outdir / "difficulty_by_operation.csv", index=False)

    # -----------------------------------
    # 4. Accuracy by table size
    # -----------------------------------
    at_best = at_best.copy()

    at_best["columns_bin"] = pd.cut(
        at_best["n_columns"],
        bins=[0, 4, 6, 9, 1000],
        labels=["<=4", "5-6", "7-9", "10+"],
    )
    at_best["rows_bin"] = pd.cut(
        at_best["n_rows"],
        bins=[0, 10, 25, 50, 100000],
        labels=["<=10", "11-25", "26-50", "50+"],
    )

    by_table = []
    for dimension in ("columns_bin", "rows_bin"):
        grouped = (
            at_best
            .groupby(["model_name", dimension], observed=True)
            .agg(n=("correct_official", "size"),
                 accuracy=("correct_official", "mean"))
            .reset_index()
            .rename(columns={dimension: "bucket"})
        )
        grouped["dimension"] = dimension
        by_table.append(grouped)

    by_table = pd.concat(by_table, ignore_index=True)
    by_table.to_csv(outdir / "difficulty_by_table.csv", index=False)

    # -----------------------------------
    # 5. Failure modes
    # -----------------------------------
    column_lookup = {
        name: properties[name]["column_names"] for name in properties
    }

    failure_modes = [
        classify_failure(
            generated_sql=row.generated_sql,
            execution_error=(
                None if pd.isna(row.execution_error) else row.execution_error
            ),
            has_result=bool(row.has_result),
            correct=bool(row.correct_official),
            schema_columns=column_lookup.get(row.table_name, []),
            api_failure=bool(row.api_failure),
        )
        for row in dataframe.itertuples(index=False)
    ]

    dataframe["failure_mode"] = failure_modes

    failures = (
        dataframe[
            dataframe.apply(
                lambda r: best.get(r["model_name"]) == r["prompt_method"],
                axis=1,
            )
        ]
        .groupby(["model_name", "failure_mode"])
        .size()
        .reset_index(name="n")
    )

    totals = failures.groupby("model_name")["n"].transform("sum")
    failures["share"] = failures["n"] / totals

    failures.to_csv(outdir / "failure_modes.csv", index=False)

    # -----------------------------------
    # REPORT
    # -----------------------------------
    pd.set_option("display.width", 220)

    print("=== OPERATION CLASSIFIER VALIDATION ===")
    print(f"Questions with gold lambda-DCS: {len(validation)}")
    print(f"Agreement with gold operation : {agreement:.1%}")
    print(
        validation.groupby(["gold", "lexical"])
        .size().reset_index(name="n")
        .sort_values("n", ascending=False).head(10).to_string(index=False)
    )

    print("\n=== QUESTION MIX ===")
    print(
        questions["operation"].value_counts()
        .rename("n").to_frame()
        .assign(share=lambda d: d["n"] / d["n"].sum())
        .round(3).to_string()
    )

    print("\n=== ACCURACY BY REQUIRED OPERATION (best method per model) ===")
    pivot = by_operation.pivot(
        index="model_name", columns="operation", values="accuracy"
    )
    order = sorted(
        pivot.columns, key=lambda c: pivot[c].mean(), reverse=True
    )
    print(pivot[order].round(3).to_string())

    print("\nMean across models, by operation:")
    print(pivot[order].mean().round(3).to_string())

    print("\n=== ACCURACY BY TABLE WIDTH / HEIGHT ===")
    for dimension in ("columns_bin", "rows_bin"):
        subset = by_table[by_table["dimension"] == dimension]
        print(f"\n{dimension}:")
        print(
            subset.pivot(
                index="model_name", columns="bucket", values="accuracy"
            ).round(3).to_string()
        )

    print("\n=== FAILURE MODES (best method per model, share of rows) ===")
    print(
        failures.pivot(
            index="model_name", columns="failure_mode", values="share"
        ).fillna(0).round(3).to_string()
    )

    print(f"\nSaved to {outdir}/")


if __name__ == "__main__":
    main()
