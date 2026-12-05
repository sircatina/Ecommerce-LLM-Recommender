import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scipy.sparse import load_npz
from implicit.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from metrics import evaluate_ranking, recall_at_k


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results" / "tuning"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = CONFIG["project"]["random_seed"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]

K_VALUES = CONFIG["evaluation"]["k_values"]

BATCH_SIZE = 128

PARAM_GRID = {
    "factors": [32, 64, 128],
    "regularization": [0.01, 0.05, 0.1],
    "alpha": [1, 10, 20, 40]
}


def load_data():

    print("\nLOADING DATA")

    matrix = load_npz(
        MODELS_DIR / "user_item_matrix.npz"
    ).tocsr()

    with open(
        MODELS_DIR / "mappings.json",
        encoding="utf-8"
    ) as file:

        mappings = json.load(file)

    user_to_idx = mappings["user_to_idx"]
    item_to_idx = mappings["item_to_idx"]

    idx_to_item = {
        idx: item_id
        for item_id, idx in item_to_idx.items()
    }

    validation = pd.read_parquet(
        PROCESSED_DIR / "validation.parquet"
    )

    ground_truth = (
        validation
        .groupby("user_id")["parent_asin"]
        .agg(set)
        .to_dict()
    )

    history = pd.read_parquet(
        PROCESSED_DIR / "user_history_train.parquet",
        columns=["user_id", "parent_asin"]
    )

    history = history[
        history["parent_asin"].isin(item_to_idx)
    ].copy()

    history["item_idx"] = (
        history["parent_asin"].map(item_to_idx)
    )

    seen_indices = (
        history
        .groupby("user_id")["item_idx"]
        .agg(lambda x: np.unique(x.to_numpy(dtype=np.int32)))
        .to_dict()
    )

    users = sorted(ground_truth.keys())

    assert all(
        user in user_to_idx
        for user in users
    )

    print(f"Matrix shape: {matrix.shape}")
    print(f"Validation users: {len(users):,}")

    return (
        matrix,
        user_to_idx,
        idx_to_item,
        ground_truth,
        seen_indices,
        users
    )


def train_configuration(matrix, params):

    model = AlternatingLeastSquares(
        factors=params["factors"],
        regularization=params["regularization"],
        alpha=params["alpha"],
        iterations=30,
        use_gpu=False,
        random_state=RANDOM_SEED,
        num_threads=4,
        calculate_training_loss=False
    )

    start = time.perf_counter()

    model.fit(
        matrix,
        show_progress=False
    )

    training_time = time.perf_counter() - start

    return model, training_time


def evaluate_model(
    model,
    user_to_idx,
    idx_to_item,
    ground_truth,
    seen_indices,
    users
):

    rows = []

    start = time.perf_counter()

    for batch_start in range(
        0, len(users), BATCH_SIZE
    ):

        batch_users = users[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_indices = [
            user_to_idx[user_id]
            for user_id in batch_users
        ]

        user_vectors = model.user_factors[
            batch_indices
        ]

        # Batch score matrix:
        # users in batch x eligible products

        batch_scores = (
            user_vectors @ model.item_factors.T
        )

        for row_idx, user_id in enumerate(batch_users):

            scores = batch_scores[row_idx]

            # Exclude every previously reviewed product.

            seen = seen_indices.get(
                user_id,
                np.array([], dtype=np.int32)
            )

            scores[seen] = -np.inf

            # Sort candidates by descending ALS score.

            ranked_indices = np.argsort(
                -scores,
                kind="stable"
            )

            ranked_indices = ranked_indices[
                np.isfinite(scores[ranked_indices])
            ][:CANDIDATE_COUNT]

            recommended = [
                idx_to_item[int(idx)]
                for idx in ranked_indices
            ]

            if len(recommended) != CANDIDATE_COUNT:
                raise ValueError(
                    f"Invalid candidate count: {user_id}"
                )

            relevant = ground_truth[user_id]

            metrics = evaluate_ranking(
                recommended,
                relevant,
                K_VALUES
            )

            metrics[
                f"candidate_recall@{CANDIDATE_COUNT}"
            ] = recall_at_k(
                recommended,
                relevant,
                CANDIDATE_COUNT
            )

            metrics["has_relevant_candidate"] = float(
                bool(set(recommended) & relevant)
            )

            rows.append(metrics)

    evaluation_time = time.perf_counter() - start

    results = pd.DataFrame(rows)

    summary = results.mean().to_dict()

    summary["users_with_relevant_candidates"] = int(
        results["has_relevant_candidate"].sum()
    )

    summary["evaluation_time_seconds"] = evaluation_time

    return summary


def run_grid_search():

    (
        matrix,
        user_to_idx,
        idx_to_item,
        ground_truth,
        seen_indices,
        users
    ) = load_data()

    combinations = list(product(
        PARAM_GRID["factors"],
        PARAM_GRID["regularization"],
        PARAM_GRID["alpha"]
    ))

    results = []

    best_key = None
    best_params = None

    candidate_metric = (
        f"candidate_recall@{CANDIDATE_COUNT}"
    )

    total_start = time.perf_counter()

    print(
        f"\nTOTAL CONFIGURATIONS: {len(combinations)}"
    )

    with threadpool_limits(
        limits=1,
        user_api="blas"
    ):

        for experiment_id, combination in enumerate(
            combinations,
            start=1
        ):

            factors, regularization, alpha = combination

            params = {
                "factors": factors,
                "regularization": regularization,
                "alpha": alpha,
                "iterations": 30,
                "use_gpu": False
            }

            print("\n" + "=" * 70)

            print(
                f"EXPERIMENT "
                f"{experiment_id}/{len(combinations)}"
            )

            print(params)

            model, training_time = train_configuration(
                matrix,
                params
            )

            metrics = evaluate_model(
                model,
                user_to_idx,
                idx_to_item,
                ground_truth,
                seen_indices,
                users
            )

            row = {
                "experiment_id": experiment_id,
                **params,
                "training_time_seconds": training_time,
                **metrics
            }

            results.append(row)

            print(
                f"Candidate Recall@20: "
                f"{metrics[candidate_metric]:.6f}"
            )

            print(
                f"Precision@10: "
                f"{metrics['precision@10']:.6f}"
            )

            print(
                f"Recall@10: "
                f"{metrics['recall@10']:.6f}"
            )

            print(
                f"NDCG@10: "
                f"{metrics['ndcg@10']:.6f}"
            )

            print(
                "Users with relevant candidates: "
                f"{metrics['users_with_relevant_candidates']}"
            )

            print(
                f"Training time: "
                f"{training_time:.2f} seconds"
            )

            # Candidate recall is the primary criterion.

            current_key = (
                metrics[candidate_metric],
                metrics["ndcg@10"],
                metrics["recall@10"]
            )

            if best_key is None or current_key > best_key:

                best_key = current_key
                best_params = params.copy()

                model.save(
                    str(MODELS_DIR / "als_tuned_model.npz")
                )

                print("NEW BEST CONFIGURATION")

            # Save intermediate results after every run.

            pd.DataFrame(results).to_csv(
                RESULTS_DIR / "als_tuning_results.csv",
                index=False
            )

            with open(
                RESULTS_DIR / "best_als_config.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    best_params,
                    file,
                    indent=4
                )

    total_time = time.perf_counter() - total_start

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            candidate_metric,
            "ndcg@10",
            "recall@10"
        ],
        ascending=False
    )

    results_df.to_csv(
        RESULTS_DIR / "als_tuning_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("TOP 10 CONFIGURATIONS")
    print("=" * 70)

    columns = [
        "experiment_id",
        "factors",
        "regularization",
        "alpha",
        candidate_metric,
        "precision@10",
        "recall@10",
        "ndcg@10",
        "users_with_relevant_candidates"
    ]

    print(
        results_df[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nBEST CONFIGURATION")

    print(
        json.dumps(
            best_params,
            indent=4
        )
    )

    print(
        f"\nTotal experiment time: "
        f"{total_time:.2f} seconds"
    )

    print("\nALS TUNING COMPLETED")


if __name__ == "__main__":
    run_grid_search()