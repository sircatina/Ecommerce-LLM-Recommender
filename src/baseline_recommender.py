import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from implicit.cpu.als import AlternatingLeastSquares


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]
MODELS_DIR = ROOT_DIR / "models"

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]


class BaselineRecommender:

    def __init__(self, stage="validation"):

        if stage not in ("validation", "test"):
            raise ValueError("Invalid evaluation stage")

        self.stage = stage

        self.model = AlternatingLeastSquares.load(
            str(MODELS_DIR / "als_tuned_model.npz")
        )

        with open(
            MODELS_DIR / "mappings.json",
            encoding="utf-8"
        ) as file:

            mappings = json.load(file)

        self.user_to_idx = mappings["user_to_idx"]
        self.item_to_idx = mappings["item_to_idx"]

        self.idx_to_item = {
            idx: item_id
            for item_id, idx in self.item_to_idx.items()
        }

        self.catalog = pd.read_parquet(
            PROCESSED_DIR / "catalog.parquet"
        ).set_index("parent_asin")

        self.history = self.load_history()

        self.seen_items = (
            self.history
            .groupby("user_id")["parent_asin"]
            .agg(set)
            .to_dict()
        )

    def load_history(self):

        history = pd.read_parquet(
            PROCESSED_DIR / "user_history_train.parquet",
            columns=["user_id", "parent_asin"]
        )

        if self.stage == "test":

            validation_history = pd.read_parquet(
                PROCESSED_DIR /
                "user_history_validation.parquet",
                columns=["user_id", "parent_asin"]
            )

            history = pd.concat(
                [history, validation_history],
                ignore_index=True
            )

        return history

    def recommend(self, user_id, n=CANDIDATE_COUNT):

        if user_id not in self.user_to_idx:
            raise ValueError(f"Unknown user: {user_id}")

        if n <= 0:
            raise ValueError("n must be positive")

        start = time.perf_counter()

        user_idx = self.user_to_idx[user_id]

        user_vector = self.model.user_factors[user_idx]

        # Calculate scores for all eligible products.

        scores = (
            self.model.item_factors @ user_vector
        ).copy()

        # Exclude all previously reviewed products.

        seen = self.seen_items.get(user_id, set())

        seen_indices = [
            self.item_to_idx[item_id]
            for item_id in seen
            if item_id in self.item_to_idx
        ]

        scores[seen_indices] = -np.inf

        # Select the highest scoring products.

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        ranked_indices = ranked_indices[
            np.isfinite(scores[ranked_indices])
        ][:n]

        recommendations = []

        for rank, item_idx in enumerate(
            ranked_indices,
            start=1
        ):

            item_id = self.idx_to_item[int(item_idx)]

            product = self.catalog.loc[item_id]

            recommendations.append({
                "rank": rank,
                "parent_asin": item_id,
                "title": product["title"],
                "als_score": float(scores[item_idx])
            })

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        recommended_ids = {
            item["parent_asin"]
            for item in recommendations
        }

        assert not recommended_ids.intersection(seen)

        assert len(recommended_ids) == len(
            recommendations
        )

        return {
            "user_id": user_id,
            "stage": self.stage,
            "latency_ms": latency_ms,
            "recommendations": recommendations
        }


def main():

    recommender = BaselineRecommender(
        stage="validation"
    )

    validation = pd.read_parquet(
        PROCESSED_DIR / "validation.parquet"
    )

    eligible_users = sorted(
        validation["user_id"].unique()
    )

    rng = np.random.default_rng(
        CONFIG["project"]["random_seed"]
    )

    user_id = str(rng.choice(eligible_users))

    print("\nSELECTED USER")
    print(user_id)

    history = pd.read_parquet(
        PROCESSED_DIR / "user_history_train.parquet"
    )

    user_history = history[
        history["user_id"] == user_id
    ].sort_values(
        "timestamp",
        ascending=False
    )

    user_history = user_history.merge(
        recommender.catalog[["title"]],
        left_on="parent_asin",
        right_index=True,
        how="left"
    )

    print("\nUSER HISTORY")

    print(
        user_history[
            ["title", "rating"]
        ].head(10).to_string(index=False)
    )

    result = recommender.recommend(user_id)

    print("\nTOP 20 RECOMMENDATIONS")

    recommendations = pd.DataFrame(
        result["recommendations"]
    )

    print(
        recommendations.to_string(index=False)
    )

    print(
        f"\nRecommendation latency: "
        f"{result['latency_ms']:.4f} ms"
    )

    print("\nBASELINE RECOMMENDATION COMPLETED")


if __name__ == "__main__":
    main()