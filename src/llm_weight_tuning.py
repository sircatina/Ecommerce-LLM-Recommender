import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from hybrid_recommender import HybridRecommender
from hybrid_ranking import build_hybrid_ranking
from metrics import evaluate_ranking, recall_at_k


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


PROCESSED_DIR = (
    ROOT_DIR / CONFIG["dataset"]["processed_dir"]
)

OUTPUT_DIR = ROOT_DIR / "results" / "llm_tuning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = OUTPUT_DIR / "validation_scores.jsonl"

WEIGHTS = CONFIG["evaluation"]["llm_weight_values"]

K_VALUES = CONFIG["evaluation"]["k_values"]

SELECTION_METRIC = CONFIG["evaluation"][
    "llm_weight_selection_metric"
]

CANDIDATE_COUNT = CONFIG["recommendation"][
    "candidate_count"
]


def load_ground_truth():

    validation = pd.read_parquet(
        PROCESSED_DIR / "validation.parquet"
    )

    return (
        validation.groupby("user_id")["parent_asin"]
        .agg(set)
        .to_dict()
    )


def load_cache():

    cache = {}

    if CACHE_PATH.exists():

        with open(
            CACHE_PATH,
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():

                    record = json.loads(line)

                    cache[record["user_id"]] = record

    return cache


def append_cache(record):

    with open(
        CACHE_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )


def find_eligible_users(recommender, ground_truth):

    eligible = []

    candidate_recalls = []

    for user_id in tqdm(
        sorted(ground_truth),
        desc="Checking ALS candidates"
    ):

        result = recommender.baseline.recommend(
            user_id,
            n=CANDIDATE_COUNT
        )

        candidate_ids = [
            item["parent_asin"]
            for item in result["recommendations"]
        ]

        relevant = ground_truth[user_id]

        candidate_recall = recall_at_k(
            candidate_ids,
            relevant,
            CANDIDATE_COUNT
        )

        candidate_recalls.append(candidate_recall)

        if set(candidate_ids).intersection(relevant):

            eligible.append(user_id)

    return eligible, candidate_recalls


def generate_scores(
    recommender,
    eligible_users,
    cache
):

    for user_id in tqdm(
        eligible_users,
        desc="LLM scoring"
    ):

        if user_id in cache:

            continue

        result = recommender.recommend(
            user_id,
            llm_weight=0.5,
            generate_explanations=False
        )

        record = {
            "user_id": user_id,

            "scored_candidates": result[
                "scoring_result"
            ]["scored_candidates"],

            "scoring_valid": result[
                "statistics"
            ]["scoring_valid"],

            "fallback_used": result[
                "statistics"
            ]["scoring_fallback_used"],

            "scoring_latency_ms": result[
                "statistics"
            ]["scoring_latency_ms"],

            "total_latency_ms": result[
                "statistics"
            ]["total_latency_ms"],

            "scoring_result": result[
                "scoring_result"
            ]
        }

        append_cache(record)

        cache[user_id] = record

    return cache


def evaluate_weights(
    cache,
    ground_truth,
    eligible_users
):

    rows = []

    for user_id in eligible_users:

        record = cache[user_id]

        relevant = ground_truth[user_id]

        for weight in WEIGHTS:

            ranking = build_hybrid_ranking(
                record["scored_candidates"],
                llm_weight=weight
            )

            recommended = [
                item["parent_asin"]
                for item in ranking
            ]

            metrics = evaluate_ranking(
                recommended,
                relevant,
                K_VALUES
            )

            rows.append({
                "user_id": user_id,

                "llm_weight": weight,

                "fallback_used": record[
                    "fallback_used"
                ],

                **metrics
            })

    return pd.DataFrame(rows)


def summarize_results(
    user_metrics,
    total_validation_users,
    eligible_users
):

    metric_columns = [

        column

        for column in user_metrics.columns

        if "@" in column
    ]

    rows = []

    for weight in WEIGHTS:

        subset = user_metrics[
            user_metrics["llm_weight"] == weight
        ]

        row = {
            "llm_weight": weight,

            "validation_users": (
                total_validation_users
            ),

            "eligible_users": len(eligible_users),

            "fallback_users": int(
                subset["fallback_used"].sum()
            )
        }

        for metric in metric_columns:

            row[f"eligible_{metric}"] = float(
                subset[metric].mean()
            )

            row[metric] = float(
                subset[metric].sum()
                / total_validation_users
            )

        rows.append(row)

    return pd.DataFrame(rows)


def main():

    start = time.perf_counter()

    print("\nLLM WEIGHT TUNING")

    print("Weights:", WEIGHTS)

    print(
        "Selection metric:",
        SELECTION_METRIC
    )

    ground_truth = load_ground_truth()

    total_users = len(ground_truth)

    print(
        "\nValidation users:",
        total_users
    )

    recommender = HybridRecommender(
        stage="validation"
    )

    try:

        eligible_users, candidate_recalls = (
            find_eligible_users(
                recommender,
                ground_truth
            )
        )

        if not eligible_users:

            raise RuntimeError(
                "No eligible validation users."
            )

        print(
            "\nEligible users:",
            len(eligible_users)
        )

        print(
            "Users with no relevant candidates:",
            total_users - len(eligible_users)
        )

        print(
            "Mean candidate recall@20:",
            sum(candidate_recalls) / total_users
        )

        cache = load_cache()

        cached_count = sum(
            user_id in cache
            for user_id in eligible_users
        )

        print(
            "\nAlready cached users:",
            cached_count
        )

        print(
            "Remaining users:",
            len(eligible_users) - cached_count
        )

        cache = generate_scores(
            recommender,
            eligible_users,
            cache
        )

        user_metrics = evaluate_weights(
            cache,
            ground_truth,
            eligible_users
        )

        summary = summarize_results(
            user_metrics,
            total_users,
            eligible_users
        )

        # Primary criterion: NDCG@10.
        # Tie-break: Recall@10.
        # Prefer the smaller LLM weight
        # if both metrics are identical.

        ranked_summary = summary.sort_values(
            by=[
                SELECTION_METRIC,
                "recall@10",
                "llm_weight"
            ],

            ascending=[
                False,
                False,
                True
            ]
        )

        best = ranked_summary.iloc[0]

        best_weight = float(
            best["llm_weight"]
        )

        user_metrics.to_csv(
            OUTPUT_DIR / "weight_user_metrics.csv",
            index=False
        )

        summary.to_csv(
            OUTPUT_DIR / "weight_summary.csv",
            index=False
        )

        elapsed = time.perf_counter() - start

        best_config = {
            "stage": "validation",

            "best_llm_weight": best_weight,

            "selection_metric": SELECTION_METRIC,

            "selection_metric_value": float(
                best[SELECTION_METRIC]
            ),

            "validation_users": total_users,

            "eligible_users": len(eligible_users),

            "candidate_recall@20": (
                sum(candidate_recalls) / total_users
            ),

            "elapsed_seconds": elapsed
        }

        with open(
            OUTPUT_DIR / "best_llm_weight.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                best_config,
                file,
                indent=4,
                allow_nan=False
            )

        print("\n" + "=" * 70)

        print("WEIGHT TUNING RESULTS")

        print(
            summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

        print("\nBEST CONFIGURATION")

        print(
            json.dumps(
                best_config,
                indent=4
            )
        )

        print(
            "\nTotal execution time:",
            round(elapsed, 2),
            "seconds"
        )

        print(
            "\nResults saved to:",
            OUTPUT_DIR
        )

    finally:

        recommender.close()

    print("\nLLM WEIGHT TUNING COMPLETED")


if __name__ == "__main__":

    main()