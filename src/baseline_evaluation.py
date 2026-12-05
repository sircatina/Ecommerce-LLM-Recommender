import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tqdm import tqdm
from threadpoolctl import threadpool_limits

from baseline_recommender import BaselineRecommender

from metrics import (
    evaluate_ranking,
    recall_at_k
)


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]

RESULTS_DIR = ROOT_DIR / "results" / "validation_tuned"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES = CONFIG["evaluation"]["k_values"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]


def load_ground_truth():

    validation = pd.read_parquet(
        PROCESSED_DIR / "validation.parquet"
    )

    ground_truth = (
        validation
        .groupby("user_id")["parent_asin"]
        .agg(set)
        .to_dict()
    )

    print(f"Evaluation users: {len(ground_truth):,}")

    print(
        "Relevant interactions:",
        len(validation)
    )

    print(
        "Average relevant products/user:",
        round(
            len(validation) / len(ground_truth),
            4
        )
    )

    return ground_truth


def evaluate_baseline():

    print("\nLOADING BASELINE RECOMMENDER")

    recommender = BaselineRecommender(
        stage="validation"
    )

    ground_truth = load_ground_truth()

    users = sorted(ground_truth.keys())

    rows = []

    recommendations_path = (
        RESULTS_DIR /
        "baseline_recommendations.jsonl"
    )

    with threadpool_limits(
        limits=1,
        user_api="blas"
    ):

        # Warm-up before measuring latency.

        print("\nWARMING UP MODEL")

        for user_id in users[:10]:

            recommender.recommend(
                user_id,
                n=CANDIDATE_COUNT
            )

        print("\nEVALUATING BASELINE")

        start = time.perf_counter()

        with open(
            recommendations_path,
            "w",
            encoding="utf-8"
        ) as file:

            for user_id in tqdm(
                users,
                desc="Evaluating ALS"
            ):

                relevant = ground_truth[user_id]

                result = recommender.recommend(
                    user_id,
                    n=CANDIDATE_COUNT
                )

                recommended = [
                    item["parent_asin"]
                    for item in result["recommendations"]
                ]

                if len(recommended) != CANDIDATE_COUNT:
                    raise ValueError(
                        f"Unexpected candidate count: {user_id}"
                    )

                metrics = evaluate_ranking(
                    recommended,
                    relevant,
                    K_VALUES
                )

                candidate_recall = recall_at_k(
                    recommended,
                    relevant,
                    CANDIDATE_COUNT
                )

                row = {
                    "user_id": user_id,

                    "relevant_products": len(relevant),

                    "candidate_count": len(recommended),

                    f"candidate_recall@{CANDIDATE_COUNT}":
                        candidate_recall,

                    "latency_ms": result["latency_ms"],

                    **metrics
                }

                rows.append(row)

                record = {
                    "user_id": user_id,

                    "ground_truth": sorted(relevant),

                    "recommendations":
                        result["recommendations"],

                    "metrics": metrics,

                    "candidate_recall":
                        candidate_recall,

                    "latency_ms":
                        result["latency_ms"]
                }

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        evaluation_time = (
            time.perf_counter() - start
        )

    return pd.DataFrame(rows), evaluation_time


def summarize_results(results, evaluation_time):

    metric_columns = [
        column
        for column in results.columns

        if column.startswith((
            "precision@",
            "recall@",
            "ndcg@",
            "hit_rate@",
            "candidate_recall@"
        ))
    ]

    summary = {
        "model": "ALS",

        "stage": "validation",

        "evaluated_users": len(results),

        "total_relevant_products": int(
            results["relevant_products"].sum()
        ),

        "average_relevant_products": float(
            results["relevant_products"].mean()
        ),

        "candidate_count": CANDIDATE_COUNT,

        "evaluation_time_seconds": evaluation_time
    }

    for column in metric_columns:

        summary[column] = float(
            results[column].mean()
        )

    latencies = results["latency_ms"]

    summary["mean_latency_ms"] = float(
        latencies.mean()
    )

    summary["median_latency_ms"] = float(
        latencies.median()
    )

    summary["p95_latency_ms"] = float(
        np.percentile(latencies, 95)
    )

    summary["min_latency_ms"] = float(
        latencies.min()
    )

    summary["max_latency_ms"] = float(
        latencies.max()
    )

    candidate_column = (
        f"candidate_recall@{CANDIDATE_COUNT}"
    )

    summary["users_with_relevant_candidates"] = int(
        (results[candidate_column] > 0).sum()
    )

    summary["users_without_relevant_candidates"] = int(
        (results[candidate_column] == 0).sum()
    )

    return summary


def save_results(results, summary):

    results.to_csv(
        RESULTS_DIR / "baseline_user_metrics.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        RESULTS_DIR / "baseline_summary.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "baseline_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )


def print_results(summary):

    print("\n" + "=" * 70)
    print("BASELINE EVALUATION RESULTS")
    print("=" * 70)

    for key, value in summary.items():

        if isinstance(value, float):

            print(f"{key:40} {value:.6f}")

        else:

            print(f"{key:40} {value}")

    print("\nSaved results to:")
    print(RESULTS_DIR)


def main():

    results, evaluation_time = evaluate_baseline()

    summary = summarize_results(
        results,
        evaluation_time
    )

    save_results(results, summary)

    print_results(summary)

    print("\nBASELINE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()