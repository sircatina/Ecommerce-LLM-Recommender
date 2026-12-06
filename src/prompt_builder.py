
import pandas as pd
import yaml

from pathlib import Path

from user_profile import (
    clean_text,
    normalize_list
)


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]

LLM_CONFIG = CONFIG["llm"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]

MAX_FEATURES = LLM_CONFIG["max_candidate_features"]
MAX_FEATURE_CHARS = LLM_CONFIG["max_feature_chars"]
MAX_DESCRIPTION_CHARS = LLM_CONFIG["max_description_chars"]
MAX_TITLE_CHARS = LLM_CONFIG["max_product_title_chars"]
MAX_STORE_CHARS = LLM_CONFIG["max_store_chars"]


class PromptBuilder:

    def __init__(self):

        print("\nLOADING PROMPT BUILDER")

        self.catalog = pd.read_parquet(
            PROCESSED_DIR / "catalog.parquet"
        )

        if self.catalog["parent_asin"].duplicated().any():

            raise ValueError(
                "Duplicate product identifiers in catalog."
            )

        self.catalog = self.catalog.set_index(
            "parent_asin"
        )

        print(
            f"Catalog products: {len(self.catalog):,}"
        )

    def format_candidate(self, recommendation):
        """
        Enrich an ALS recommendation with real catalog data.
        """

        product_id = recommendation["parent_asin"]

        if product_id not in self.catalog.index:

            raise ValueError(
                f"Unknown product: {product_id}"
            )

        product = self.catalog.loc[product_id]

        if not bool(product["is_candidate"]):

            raise ValueError(
                f"Product is not an eligible candidate: {product_id}"
            )

        categories = normalize_list(
            product["categories"]
        )

        features = normalize_list(
            product["features"]
        )

        features = [
            clean_text(feature, MAX_FEATURE_CHARS)
            for feature in features[:MAX_FEATURES]
        ]

        descriptions = normalize_list(
            product["description"]
        )

        description = clean_text(
            " ".join(descriptions),
            MAX_DESCRIPTION_CHARS
        )

        candidate = {
            "parent_asin": product_id,

            "als_rank": int(
                recommendation["rank"]
            ),

            "als_score": round(
                float(recommendation["als_score"]),
                6
            ),

            "title": clean_text(
                product["title"],
                MAX_TITLE_CHARS
            ),

            "categories": categories,

            "features": features
        }

        if description:

            candidate["description"] = description

        store = clean_text(
            product["store"],
            MAX_STORE_CHARS
        )

        if store:

            candidate["store"] = store

        return candidate

    def build_candidates(self, recommendations):
        """
        Prepare and validate the complete ALS candidate list.
        """

        if len(recommendations) != CANDIDATE_COUNT:

            raise ValueError(
                f"Expected {CANDIDATE_COUNT} candidates, "
                f"received {len(recommendations)}."
            )

        candidate_ids = [
            item["parent_asin"]
            for item in recommendations
        ]

        if len(set(candidate_ids)) != len(candidate_ids):

            raise ValueError(
                "Duplicate products in ALS recommendations."
            )

        ranks = [
            item["rank"]
            for item in recommendations
        ]

        if ranks != list(range(1, CANDIDATE_COUNT + 1)):

            raise ValueError(
                "Invalid ALS ranking."
            )

        candidates = [
            self.format_candidate(item)
            for item in recommendations
        ]

        return candidates
