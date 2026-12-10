"""
Apply the corrected OTT-QA error taxonomy to already-generated result CSVs,
without re-running retrieval.

The original pipeline assigned `RERANKER_DROP` whenever the gold table was
retrieved but fell outside the final top-k — including in the baseline run,
where no re-ranker existed. In that run the correct label is `TOP_K_CUTOFF`
(the top-20 list was truncated to top-10).

Also stamps `execution_environment=local`, so latency columns are not later
compared against API-served latencies.

Usage:
    python -m scripts.fix_ottqa_labels
"""

import argparse

import pandas as pd


def relabel(path):

    dataframe = pd.read_csv(path)

    if "reranker_used" not in dataframe.columns:
        print(f"{path}: no reranker_used column, skipping")
        return

    reranker_used = dataframe["reranker_used"].astype(bool)

    mislabelled = (
        (dataframe["error_category"] == "RERANKER_DROP") & (~reranker_used)
    )

    count = int(mislabelled.sum())

    dataframe.loc[mislabelled, "error_category"] = "TOP_K_CUTOFF"

    dataframe["execution_environment"] = "local"

    dataframe.to_csv(path, index=False)

    print(f"{path}: {count} rows RERANKER_DROP -> TOP_K_CUTOFF")
    print(dataframe["error_category"].value_counts().to_string())
    print()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "paths",
        nargs="*",
        default=[
            "results/ottqa_results.csv",
            "results/ottqa_results_reranked.csv",
        ],
    )
    args = parser.parse_args()

    for path in args.paths:
        relabel(path)


if __name__ == "__main__":
    main()
