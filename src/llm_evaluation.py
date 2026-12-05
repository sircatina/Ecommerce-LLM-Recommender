import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from hybrid_recommender import HybridRecommender
from metrics import evaluate_ranking, recall_at_k


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


PROCESSED_DIR = (
    ROOT_DIR / CONFIG["dataset"]["processed_dir"]
)

OUTPUT_DIR = ROOT_DIR / "results" / "test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = OUTPUT_DIR / "test_recommendations.jsonl"

SAMPLE_PATH = OUTPUT_DIR / "sampled_users.json"

SEED = CONFIG["project"]["random_seed"]

K_VALUES = CONFIG["evaluation"]["k_values"]

PILOT_USERS = CONFIG["evaluation"]["pilot_users"]

MAX_TEST_USERS = CONFIG["evaluation"]["max_test_users"]

LLM_WEIGHT = CONFIG["recommendation"]["llm_weight"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]

FINAL_COUNT = CONFIG["recommendation"]["final_count"]


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot"
    )

    return parser.parse_args()


def load_ground_truth():

    test = pd.read_parquet(
        PROCESSED_DIR / "test.parquet"
    )

    return (
        test.groupby("user_id")["parent_asin"]
        .agg(set)
        .to_dict()
    )


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )


def select_users(ground_truth):

    available_users = sorted(ground_truth)

    rng = np.random.default_rng(SEED)

    sample_size = min(
        MAX_TEST_USERS,
        len(available_users)
    )

    sampled_users = rng.choice(
        available_users,
        size=sample_size,
        replace=False
    ).tolist()

    sample = {
        "stage": "test",
        "random_seed": SEED,
        "available_users": len(available_users),
        "sample_size": sample_size,
        "user_ids": sampled_users
    }

    if SAMPLE_PATH.exists():

        with open(
            SAMPLE_PATH,
            encoding="utf-8"
        ) as file:

            previous_sample = json.load(file)

        if previous_sample != sample:

            raise RuntimeError(
                "Existing sample differs from "
                "the current experiment configuration."
            )

    else:

        save_json(SAMPLE_PATH, sample)

    return sampled_users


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

                    if record["stage"] != "test":

                        raise RuntimeError(
                            "Invalid cached evaluation stage."
                        )

                    if record["llm_weight"] != LLM_WEIGHT:

                        raise RuntimeError(
                            "Cached LLM weight differs "
                            "from the current configuration."
                        )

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

        file.flush()


def evaluate_user(
    recommender,
    user_id,
    relevant
):

    result = recommender.recommend(
        user_id,
        llm_weight=LLM_WEIGHT,
        generate_explanations=True
    )

    baseline_ids = [
        item["parent_asin"]

        for item in result[
            "baseline_recommendations"
        ]
    ]

    hybrid_ids = [
        item["parent_asin"]

        for item in result[
            "hybrid_recommendations"
        ]
    ]

    candidate_ids = [
        item["parent_asin"]

        for item in result[
            "baseline_candidates"
        ]
    ]

    baseline_metrics = evaluate_ranking(
        baseline_ids,
        relevant,
        K_VALUES
    )

    hybrid_metrics = evaluate_ranking(
        hybrid_ids,
        relevant,
        K_VALUES
    )

    candidate_recall = recall_at_k(
        candidate_ids,
        relevant,
        CANDIDATE_COUNT
    )

    candidate_hits = len(
        set(candidate_ids).intersection(relevant)
    )

    result["evaluation"] = {

        "ground_truth": sorted(relevant),

        "relevant_products": len(relevant),

        "candidate_hits": candidate_hits,

        "candidate_recall@20": candidate_recall,

        "has_relevant_candidate": (
            candidate_hits > 0
        ),

        "baseline_metrics": baseline_metrics,

        "hybrid_metrics": hybrid_metrics
    }

    return result


def build_user_metrics(records):

    rows = []

    for record in records:

        evaluation = record["evaluation"]

        statistics = record["statistics"]

        row = {

            "user_id": record["user_id"],

            "relevant_products": evaluation[
                "relevant_products"
            ],

            "candidate_hits": evaluation[
                "candidate_hits"
            ],

            "candidate_recall@20": evaluation[
                "candidate_recall@20"
            ],

            "has_relevant_candidate": evaluation[
                "has_relevant_candidate"
            ],

            "baseline_latency_ms": statistics[
                "baseline_latency_ms"
            ],

            "hybrid_latency_ms": statistics[
                "total_latency_ms"
            ],

            "profile_latency_ms": statistics[
                "profile_latency_ms"
            ],

            "catalog_latency_ms": statistics[
                "catalog_latency_ms"
            ],

            "scoring_latency_ms": statistics[
                "scoring_latency_ms"
            ],

            "ranking_latency_ms": statistics[
                "ranking_latency_ms"
            ],

            "explanation_latency_ms": statistics[
                "explanation_latency_ms"
            ],

            "top_k_overlap": statistics[
                "top_k_overlap"
            ],

            "top_k_overlap_ratio": statistics[
                "top_k_overlap_ratio"
            ],

            "scoring_fallback_used": statistics[
                "scoring_fallback_used"
            ],

            "valid_llm_explanations": statistics[
                "valid_llm_explanations"
            ],

            "fallback_explanations": statistics[
                "fallback_explanations"
            ],

            "total_llm_requests": statistics[
                "total_llm_requests"
            ],

            "total_input_tokens": statistics[
                "total_input_tokens"
            ],

            "total_output_tokens": statistics[
                "total_output_tokens"
            ]
        }

        for metric, value in evaluation[
            "baseline_metrics"
        ].items():

            row[f"baseline_{metric}"] = value

        for metric, value in evaluation[
            "hybrid_metrics"
        ].items():

            row[f"hybrid_{metric}"] = value

            row[f"delta_{metric}"] = (
                value
                - evaluation["baseline_metrics"][metric]
            )

        rows.append(row)

    return pd.DataFrame(rows)


def summarize_ranking(user_metrics):

    rows = []

    subsets = {

        "all_users": user_metrics,

        "candidate_hit_users": user_metrics[
            user_metrics["has_relevant_candidate"]
        ]
    }

    for subset_name, subset in subsets.items():

        if subset.empty:

            continue

        for k in K_VALUES:

            for metric_name in (
                "precision",
                "recall",
                "ndcg",
                "hit_rate"
            ):

                metric = f"{metric_name}@{k}"

                baseline = float(
                    subset[f"baseline_{metric}"].mean()
                )

                hybrid = float(
                    subset[f"hybrid_{metric}"].mean()
                )

                absolute_change = hybrid - baseline

                relative_change = (
                    absolute_change / baseline * 100
                    if baseline > 0
                    else None
                )

                rows.append({

                    "subset": subset_name,

                    "users": len(subset),

                    "metric": metric,

                    "baseline": baseline,

                    "hybrid": hybrid,

                    "absolute_change": absolute_change,

                    "relative_change_percent": (
                        relative_change
                    )
                })

    return pd.DataFrame(rows)


def summarize_latency(user_metrics):

    rows = []

    for system, column in [

        ("ALS", "baseline_latency_ms"),

        ("ALS + LLM", "hybrid_latency_ms")
    ]:

        values = user_metrics[column]

        rows.append({

            "system": system,

            "mean_ms": float(values.mean()),

            "median_ms": float(values.median()),

            "p95_ms": float(values.quantile(0.95)),

            "min_ms": float(values.min()),

            "max_ms": float(values.max())
        })

    return pd.DataFrame(rows)


def summarize_pipeline(user_metrics):

    total_users = len(user_metrics)

    total_explanations = total_users * FINAL_COUNT

    valid_explanations = int(
        user_metrics["valid_llm_explanations"].sum()
    )

    fallback_explanations = int(
        user_metrics["fallback_explanations"].sum()
    )

    scoring_fallback_users = int(
        user_metrics["scoring_fallback_used"].sum()
    )

    return {

        "stage": "test",

        "llm_weight": LLM_WEIGHT,

        "evaluated_users": total_users,

        "users_with_relevant_candidates": int(
            user_metrics["has_relevant_candidate"].sum()
        ),

        "mean_candidate_recall@20": float(
            user_metrics["candidate_recall@20"].mean()
        ),

        "mean_top_k_overlap": float(
            user_metrics["top_k_overlap"].mean()
        ),

        "mean_top_k_overlap_ratio": float(
            user_metrics["top_k_overlap_ratio"].mean()
        ),

        "scoring_fallback_users": scoring_fallback_users,

        "scoring_fallback_rate": (
            scoring_fallback_users / total_users
        ),

        "total_explanations": total_explanations,

        "valid_llm_explanations": valid_explanations,

        "fallback_explanations": fallback_explanations,

        "valid_llm_explanation_rate": (
            valid_explanations / total_explanations
        ),

        "fallback_explanation_rate": (
            fallback_explanations / total_explanations
        ),

        "total_llm_requests": int(
            user_metrics["total_llm_requests"].sum()
        ),

        "total_input_tokens": int(
            user_metrics["total_input_tokens"].sum()
        ),

        "total_output_tokens": int(
            user_metrics["total_output_tokens"].sum()
        ),

        "mean_profile_latency_ms": float(
            user_metrics["profile_latency_ms"].mean()
        ),

        "mean_catalog_latency_ms": float(
            user_metrics["catalog_latency_ms"].mean()
        ),

        "mean_scoring_latency_ms": float(
            user_metrics["scoring_latency_ms"].mean()
        ),

        "mean_ranking_latency_ms": float(
            user_metrics["ranking_latency_ms"].mean()
        ),

        "mean_explanation_latency_ms": float(
            user_metrics["explanation_latency_ms"].mean()
        )
    }


def export_explanations(records, output_dir):

    rows = []

    for record in records:

        for item in record["hybrid_recommendations"]:

            rows.append({

                "user_id": record["user_id"],

                "parent_asin": item["parent_asin"],

                "product_title": item["title"],

                "als_rank": item["als_rank"],

                "hybrid_rank": item["hybrid_rank"],

                "llm_score": item["llm_score"],

                "explanation": item["explanation"],

                "explanation_source": item[
                    "explanation_source"
                ],

                "fallback_used": item[
                    "explanation_fallback_used"
                ],

                "connection_strength": item[
                    "connection_strength"
                ],

                "history_evidence": json.dumps(
                    item["history_evidence"],
                    ensure_ascii=False
                ),

                "catalog_evidence": json.dumps(
                    item["catalog_evidence"],
                    ensure_ascii=False
                )
            })

    explanations = pd.DataFrame(rows)

    explanations.to_csv(
        output_dir / "explanations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return explanations


def main():

    args = parse_arguments()

    start = time.perf_counter()

    print("\nCOMPARATIVE TEST EVALUATION")

    print("Mode:", args.mode)

    print("LLM weight:", LLM_WEIGHT)

    ground_truth = load_ground_truth()

    sampled_users = select_users(ground_truth)

    if args.mode == "pilot":

        selected_users = sampled_users[:PILOT_USERS]

    else:

        selected_users = sampled_users

    output_dir = OUTPUT_DIR / args.mode

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nAvailable test users:", len(ground_truth))

    print("Total sampled users:", len(sampled_users))

    print("Selected users:", len(selected_users))

    cache = load_cache()

    cached_count = sum(
        user_id in cache
        for user_id in selected_users
    )

    print("Already evaluated:", cached_count)

    print(
        "Remaining users:",
        len(selected_users) - cached_count
    )

    recommender = HybridRecommender(
        stage="test"
    )

    try:

        for user_id in tqdm(
            selected_users,
            desc="Evaluating users"
        ):

            if user_id in cache:

                continue

            result = evaluate_user(
                recommender,
                user_id,
                ground_truth[user_id]
            )

            append_cache(result)

            cache[user_id] = result

    finally:

        recommender.close()

    records = [
        cache[user_id]
        for user_id in selected_users
    ]

    user_metrics = build_user_metrics(records)

    ranking_summary = summarize_ranking(
        user_metrics
    )

    latency_summary = summarize_latency(
        user_metrics
    )

    pipeline_summary = summarize_pipeline(
        user_metrics
    )

    user_metrics.to_csv(
        output_dir / "user_metrics.csv",
        index=False
    )

    ranking_summary.to_csv(
        output_dir / "ranking_summary.csv",
        index=False
    )

    latency_summary.to_csv(
        output_dir / "latency_summary.csv",
        index=False
    )

    explanations = export_explanations(
        records,
        output_dir
    )

    pipeline_summary["elapsed_run_seconds"] = (
        time.perf_counter() - start
    )

    save_json(
        output_dir / "pipeline_summary.json",
        pipeline_summary
    )

    print("\n" + "=" * 70)

    print("RANKING RESULTS")

    print(
        ranking_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)

    print("LATENCY RESULTS")

    print(
        latency_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\n" + "=" * 70)

    print("PIPELINE SUMMARY")

    print(
        json.dumps(
            pipeline_summary,
            indent=4
        )
    )

    print(
        "\nExported explanations:",
        len(explanations)
    )

    print("\nResults saved to:", output_dir)

    print("\nCOMPARATIVE EVALUATION COMPLETED")


if __name__ == "__main__":

    main()