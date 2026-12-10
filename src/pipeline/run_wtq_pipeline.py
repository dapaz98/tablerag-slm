"""
Text-to-SQL benchmark over WikiTableQuestions.

Runs every (model, prompt method, question) combination, executes the
generated SQL and records one row per experiment.

Correctness recorded here is the cheap inline check (first cell, exact
string). It is kept for backwards compatibility with the existing CSVs, but
it is NOT the metric to report: run `python -m scripts.reevaluate_wtq`
afterwards to score the same CSV with the official WikiTableQuestions
denotation metric.

Examples:
    python -m src.pipeline.run_wtq_pipeline
    python -m src.pipeline.run_wtq_pipeline --max-samples 50
    python -m src.pipeline.run_wtq_pipeline --models openai/gpt-oss-120b
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.text_to_sql.load_wtq_questions import WTQQuestionLoader
from src.text_to_sql.schema_extractor import SchemaExtractor
from src.text_to_sql.prompt_builder import PromptBuilder
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.execute_sql import SQLExecutor
from src.text_to_sql.sql_cleaner import clean_sql
from src.text_to_sql.together_sql_generator import (
    TogetherSQLGenerator,
    EmptyGenerationError,
)
from src.retrieval.embedding_retriever import EmbeddingRetriever
from src.retrieval.table_content_loader import TableContentLoader


# =====================================
# DEFAULTS
# =====================================

TOGETHER_MODELS = [
    "openai/gpt-oss-120b",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
]

MODELS = [
    "llama3.2:3b",
    "deepseek-coder:6.7b",
    "qwen2.5-coder:7b",
    "gemma4:e4b",
    "openai/gpt-oss-120b",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo",
]

MODEL_DISPLAY_NAMES = {
    "openai/gpt-oss-120b": "gpt-oss-120b",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": "llama-3.3-70b",
}

PROMPT_METHODS = [
    "zero-shot",
    "content-aware",
    "embedding-retrieval",
    "embedding-content-aware",
    "schema-linking",
]

# The number of questions the published results were produced with.
DEFAULT_MAX_SAMPLES = 1000

DATASET_PATH = "data/raw/WikiTableQuestions/data/random-split-1-dev.tsv"
DATABASE_PATH = "data/databases/wikitablequestions.db"
RESULTS_PATH = "results/final_benchmark.csv"

TOP_K_ROWS = 5
TOP_K_COLUMNS = 5
SAMPLE_ROWS = 3

# Rows carrying this flag are API/harness failures, not wrong answers, and
# must be excluded from the denominator when reporting accuracy.
API_FAILURE_MARKER = "API_FAILURE"


def parse_args():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--max-samples", type=int,
                        default=DEFAULT_MAX_SAMPLES)
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="Subset of models to run.")
    parser.add_argument("--prompt-methods", nargs="+",
                        default=PROMPT_METHODS,
                        choices=PROMPT_METHODS)
    parser.add_argument("--dataset-path", default=DATASET_PATH)
    parser.add_argument("--database-path", default=DATABASE_PATH)
    parser.add_argument("--results-path", default=RESULTS_PATH)
    parser.add_argument("--max-tokens", type=int,
                        default=TogetherSQLGenerator.DEFAULT_MAX_TOKENS,
                        help="Token budget for Together AI models.")

    return parser.parse_args()


def save_results(results, path):

    Path(path).parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(path, index=False)


def load_previous_results(results_path):
    """
    Resume a previous run.

    Rows flagged as API failures are dropped so they get retried; everything
    else is kept and skipped.
    """

    path = Path(results_path)

    if not path.exists():
        return [], set()

    existing_df = pd.read_csv(results_path, low_memory=False)

    if "api_failure" in existing_df.columns:
        retry_mask = existing_df["api_failure"].fillna(False).astype(bool)
    else:
        # Older CSVs predate the flag: an empty generation shows up as a
        # null generated_sql.
        retry_mask = existing_df["generated_sql"].isna()

    successful_df = existing_df[~retry_mask]

    processed = set(
        zip(
            successful_df["model_name"],
            successful_df["prompt_method"],
            successful_df["question_id"],
        )
    )

    print(
        f"[RESUMING] {len(processed)} already processed, "
        f"{int(retry_mask.sum())} to reprocess."
    )

    return successful_df.to_dict("records"), processed


def build_prompt(
    prompt_method,
    sample,
    columns,
    schema_extractor,
    table_loader,
    retriever,
    prompt_builder,
):
    """
    Returns (prompt, retrieved_rows).

    Only the five methods in PROMPT_METHODS are supported. The previous
    version also branched on "few-shot" and "cot", which called
    PromptBuilder methods that do not exist.
    """

    question = sample["question"]
    table_name = sample["table_name"]

    if prompt_method == "zero-shot":

        return prompt_builder.build_zero_shot_prompt(
            question, table_name, columns
        ), None

    if prompt_method == "content-aware":

        sample_rows = schema_extractor.get_sample_rows(
            table_name, limit=SAMPLE_ROWS
        )

        return prompt_builder.build_content_aware_prompt(
            question, table_name, columns, sample_rows
        ), None

    # The three remaining methods all retrieve the same top-k rows.
    rows_df = table_loader.get_table_rows(table_name)

    rows_text = [
        " | ".join(row.astype(str))
        for _, row in rows_df.iterrows()
    ]

    top_rows = retriever.retrieve_top_k_rows(
        question, rows_text, k=TOP_K_ROWS
    )

    if prompt_method == "embedding-retrieval":

        prompt = prompt_builder.build_embedding_prompt(
            question, table_name, columns, top_rows
        )

    elif prompt_method == "embedding-content-aware":

        prompt = prompt_builder.build_embedding_content_aware_prompt(
            question, table_name, columns, top_rows
        )

    elif prompt_method == "schema-linking":

        prompt = prompt_builder.build_schema_linking_prompt(
            question, table_name, columns, top_rows,
            top_k_columns=TOP_K_COLUMNS
        )

    else:
        raise ValueError(f"Invalid prompt method: {prompt_method}")

    return prompt, top_rows


def main():

    load_dotenv()

    args = parse_args()

    loader = WTQQuestionLoader(args.dataset_path)
    loader.load_dataset()
    questions = loader.get_all_questions()

    schema_extractor = SchemaExtractor(args.database_path)
    retriever = EmbeddingRetriever()
    table_loader = TableContentLoader(args.database_path)

    # Reuse the retriever's encoder for schema linking instead of loading a
    # second copy of the same BGE model into memory.
    prompt_builder = PromptBuilder(embedding_model=retriever.model)

    sql_executor = SQLExecutor(args.database_path)

    results, processed = load_previous_results(args.results_path)

    for model_name in args.models:

        display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

        print("\n======================")
        print(f"MODEL: {display_name}")
        print("======================")

        if model_name in TOGETHER_MODELS:
            sql_generator = TogetherSQLGenerator(
                api_key=os.getenv("TOGETHER_API_KEY"),
                model_name=model_name,
                max_tokens=args.max_tokens,
            )
        else:
            sql_generator = SQLGenerator(model_name)

        for prompt_method in args.prompt_methods:

            print("\n----------------------")
            print(f"PROMPT: {prompt_method}")
            print("----------------------")

            for sample in questions[:args.max_samples]:

                generated_sql = None

                key = (
                    display_name,
                    prompt_method,
                    sample["question_id"],
                )

                if key in processed:
                    print(f"[SKIP] {sample['question_id']}")
                    continue

                try:

                    question_id = sample["question_id"]
                    table_name = sample["table_name"]
                    gold_answer = str(sample["gold_answer"]).strip()

                    columns = schema_extractor.get_table_schema(table_name)

                    prompt, retrieved_rows = build_prompt(
                        prompt_method,
                        sample,
                        columns,
                        schema_extractor,
                        table_loader,
                        retriever,
                        prompt_builder,
                    )

                    prompt_tokens = len(prompt.split())

                    generation_start = time.time()

                    generated_sql = sql_generator.generate_sql(prompt)

                    latency_seconds = time.time() - generation_start

                    generated_sql = clean_sql(generated_sql)

                    sql_generated = bool(
                        generated_sql is not None and generated_sql != ""
                    )

                    execution_success = True
                    has_result = False
                    execution_error = None
                    result = None

                    try:

                        result = sql_executor.execute_query(generated_sql)

                        if result is not None and len(result) > 0:
                            has_result = True

                    except Exception as e:

                        execution_success = False
                        execution_error = str(e)

                        print(f"[EXECUTION ERROR] {e}")

                    predicted_answer = None

                    if has_result:
                        try:
                            predicted_answer = str(
                                result.iloc[0, 0]
                            ).strip()
                        except Exception:
                            predicted_answer = None

                    # Cheap inline check only — the reported metric comes
                    # from scripts/reevaluate_wtq.py.
                    is_correct = (
                        str(predicted_answer).strip().lower()
                        == str(gold_answer).strip().lower()
                    )

                    results.append({
                        "question_id": question_id,
                        "model_name": display_name,
                        "prompt_method": prompt_method,
                        "question": sample["question"],
                        "table_name": table_name,
                        "columns": str(columns),
                        "prompt": prompt,
                        "generated_sql": generated_sql,
                        "predicted_answer": predicted_answer,
                        "gold_answer": gold_answer,
                        "execution_success": execution_success,
                        "has_result": has_result,
                        "correct": is_correct,
                        "latency_seconds": latency_seconds,
                        "execution_error": execution_error,
                        "prompt_tokens": prompt_tokens,
                        "retrieved_rows": str(retrieved_rows),
                        "sql_generated": sql_generated,
                        "api_failure": False,
                    })

                    save_results(results, args.results_path)

                    print(
                        f"[OK] {question_id} "
                        f"| Model: {display_name} "
                        f"| Prompt: {prompt_method} "
                        f"| Exec: {execution_success} "
                        f"| Result: {has_result} "
                        f"| Correct: {is_correct}"
                    )

                except Exception as e:

                    # An empty completion or an exhausted retry budget is an
                    # API failure. It must NOT be scored as a wrong answer.
                    is_api_failure = isinstance(e, EmptyGenerationError) or (
                        "exhausted" in str(e).lower()
                    )

                    label = (
                        API_FAILURE_MARKER if is_api_failure
                        else "PIPELINE ERROR"
                    )

                    print(f"[{label}] {e}")

                    results.append({
                        "question_id": sample.get("question_id"),
                        "model_name": display_name,
                        "prompt_method": prompt_method,
                        "question": sample.get("question"),
                        "table_name": sample.get("table_name"),
                        "columns": None,
                        "prompt": None,
                        "generated_sql": generated_sql,
                        "predicted_answer": None,
                        "gold_answer": str(
                            sample.get("gold_answer", "")
                        ).strip(),
                        "execution_success": False,
                        "has_result": False,
                        "correct": False,
                        "latency_seconds": None,
                        "execution_error": str(e),
                        "prompt_tokens": None,
                        "retrieved_rows": None,
                        "sql_generated": False,
                        "api_failure": is_api_failure,
                    })

                    save_results(results, args.results_path)

    report(args.results_path)


def report(results_path):

    results_dataframe = pd.read_csv(results_path, low_memory=False)

    if results_dataframe.empty:
        print("\n======================")
        print("NO RESULTS GENERATED")
        print("======================")
        return

    if "api_failure" in results_dataframe.columns:

        failures = int(
            results_dataframe["api_failure"].fillna(False).sum()
        )

        if failures:
            print(
                f"\n[WARNING] {failures} rows are API failures "
                f"(empty generation / exhausted retries). They are excluded "
                f"from the accuracy denominator below."
            )

        scored = results_dataframe[
            ~results_dataframe["api_failure"].fillna(False).astype(bool)
        ]

    else:
        scored = results_dataframe

    print("\n======================")
    print("FINAL RESULTS (inline metric — see scripts/reevaluate_wtq.py)")
    print("======================")

    summary = (
        scored
        .groupby(["model_name", "prompt_method"])
        .agg({
            "correct": "mean",
            "sql_generated": "mean",
            "execution_success": "mean",
            "has_result": "mean",
            "prompt_tokens": "mean",
            "latency_seconds": "mean",
        })
        .reset_index()
    )

    print(summary)

    print("\n======================")
    print("TOP EXECUTION ERRORS")
    print("======================")

    print(
        results_dataframe["execution_error"]
        .dropna()
        .value_counts()
        .head(10)
    )

    print("\n======================")
    print("CSV SAVED")
    print("======================")

    print(results_path)


if __name__ == "__main__":
    main()
