import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from pathlib import Path

import pandas as pd
import yaml

from user_profile import (
    UserProfileBuilder,
    clean_text,
    normalize_list
)

from baseline_recommender import BaselineRecommender


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]

PROMPT_PATH = (
    ROOT_DIR / "prompts" / "reranking_prompt.txt"
)

LLM_CONFIG = CONFIG["llm"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]
FINAL_COUNT = CONFIG["recommendation"]["final_count"]

MAX_FEATURES = LLM_CONFIG["max_candidate_features"]
MAX_FEATURE_CHARS = LLM_CONFIG["max_feature_chars"]
MAX_DESCRIPTION_CHARS = LLM_CONFIG["max_description_chars"]
MAX_TITLE_CHARS = LLM_CONFIG["max_product_title_chars"]
MAX_STORE_CHARS = LLM_CONFIG["max_store_chars"]


class PromptBuilder:

    def __init__(self):

        print("\nLOADING PROMPT BUILDER")

        self.system_prompt = PROMPT_PATH.read_text(
            encoding="utf-8"
        ).strip()

        if not self.system_prompt:

            raise ValueError(
                "The system prompt is empty."
            )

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

        print(
            f"System prompt: {len(self.system_prompt):,} characters"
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
        Prepare the complete ALS candidate list.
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


    def build_response_schema(self, profile, candidates):

        """
        Define the expected structured LLM response.
        """

        candidate_ids = [
            item["parent_asin"]
            for item in candidates
        ]

        history_ids = [
            item["parent_asin"]
            for item in profile["history"]
        ]

        schema = {
            "type": "object",

            "properties": {

                "reranked_product_ids": {
                    "type": "array",

                    "items": {
                        "type": "string",
                        "enum": candidate_ids
                    },

                    "minItems": CANDIDATE_COUNT,
                    "maxItems": CANDIDATE_COUNT,
                    "uniqueItems": True
                },

                "explanations": {
                    "type": "array",

                    "minItems": FINAL_COUNT,
                    "maxItems": FINAL_COUNT,

                    "items": {
                        "type": "object",

                        "properties": {

                            "parent_asin": {
                                "type": "string",
                                "enum": candidate_ids
                            },

                            "explanation": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": 500
                            },

                            "history_evidence": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 2,

                                "items": {
                                    "type": "object",

                                    "properties": {

                                        "parent_asin": {
                                            "type": "string",
                                            "enum": history_ids
                                        },

                                        "rating": {
                                            "type": "number",
                                            "minimum": 1,
                                            "maximum": 5
                                        },

                                        "evidence": {
                                            "type": "string",
                                            "minLength": 1
                                        }
                                    },

                                    "required": [
                                        "parent_asin",
                                        "rating",
                                        "evidence"
                                    ],

                                    "additionalProperties": False
                                }
                            },

                            "catalog_evidence": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 2,

                                "items": {
                                    "type": "object",

                                    "properties": {

                                        "field": {
                                            "type": "string",

                                            "enum": [
                                                "title",
                                                "categories",
                                                "features",
                                                "description",
                                                "store"
                                            ]
                                        },

                                        "value": {
                                            "type": "string",
                                            "minLength": 1
                                        }
                                    },

                                    "required": [
                                        "field",
                                        "value"
                                    ],

                                    "additionalProperties": False
                                }
                            }
                        },

                        "required": [
                            "parent_asin",
                            "explanation",
                            "history_evidence",
                            "catalog_evidence"
                        ],

                        "additionalProperties": False
                    }
                }
            },

            "required": [
                "reranked_product_ids",
                "explanations"
            ],

            "additionalProperties": False
        }

        return schema


    def build_prompt(self, profile, baseline_result):

        """
        Combine user history, candidates and instructions.
        """

        if profile["user_id"] != baseline_result["user_id"]:

            raise ValueError(
                "Profile and recommendations belong "
                "to different users."
            )

        if profile["stage"] != baseline_result["stage"]:

            raise ValueError(
                "Profile and baseline stages do not match."
            )

        candidates = self.build_candidates(
            baseline_result["recommendations"]
        )

        history_ids = {
            item["parent_asin"]
            for item in profile["history"]
        }

        candidate_ids = {
            item["parent_asin"]
            for item in candidates
        }

        if history_ids.intersection(candidate_ids):

            raise ValueError(
                "Previously reviewed products found "
                "in candidate list."
            )

        input_data = {
            "task": {
                "candidate_count": CANDIDATE_COUNT,
                "final_count": FINAL_COUNT
            },

            "user_profile": profile,

            "candidate_products": candidates
        }

        input_json = json.dumps(
            input_data,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":")
        )

        user_prompt = (
            "Analyze the following user profile and "
            "candidate products.\n\n"

            "Rerank all candidate products and generate "
            "personalized explanations for the first "
            f"{FINAL_COUNT} products.\n\n"

            "For history_evidence, copy an exact excerpt "
            "from the selected historical product title, "
            "review title or review text.\n"

            "For catalog_evidence, copy an exact value "
            "or excerpt from the specified field of "
            "the candidate product being explained.\n"

            "Return explanations in the same order "
            "as the first products in the reranked list.\n\n"

            "If the evidence is weak, state that the "
            "recommendation is tentative. Do not invent "
            "a connection to the user's preferences.\n\n"

            "INPUT DATA:\n"

            + input_json
        )

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        response_schema = self.build_response_schema(
            profile,
            candidates
        )

        return {
            "user_id": profile["user_id"],

            "stage": profile["stage"],

            "messages": messages,

            "response_schema": response_schema,

            "input_data": input_data
        }


def main():

    user_id = "AEEVZJ5JMRYIB2ULMSEQ7T266OWQ"

    stage = "validation"

    profile_builder = UserProfileBuilder(
        stage=stage
    )

    baseline = BaselineRecommender(
        stage=stage
    )

    prompt_builder = PromptBuilder()

    profile = profile_builder.build_profile(
        user_id
    )

    baseline_result = baseline.recommend(
        user_id,
        n=CANDIDATE_COUNT
    )

    prompt = prompt_builder.build_prompt(
        profile,
        baseline_result
    )

    print("\n" + "=" * 70)
    print("CANDIDATE PRODUCTS")
    print("=" * 70)

    for candidate in prompt["input_data"]["candidate_products"]:

        print(
            f"\nRank: {candidate['als_rank']}"
        )

        print(
            f"Product: {candidate['title']}"
        )

        print(
            f"ID: {candidate['parent_asin']}"
        )

        print(
            f"ALS score: {candidate['als_score']}"
        )

        print(
            "Categories:",
            candidate["categories"]
        )

        print(
            "Features:",
            candidate["features"]
        )

        print(
            "Description:",
            candidate.get("description", "Not available")
        )

    print("\n" + "=" * 70)
    print("PROMPT STATISTICS")
    print("=" * 70)

    system_chars = len(
        prompt["messages"][0]["content"]
    )

    user_chars = len(
        prompt["messages"][1]["content"]
    )

    total_chars = system_chars + user_chars

    print("User:", user_id)

    print(
        "History items:",
        profile["selected_history_count"]
    )

    print(
        "Candidate products:",
        len(prompt["input_data"]["candidate_products"])
    )

    print(
        "System prompt characters:",
        system_chars
    )

    print(
        "User prompt characters:",
        user_chars
    )

    print(
        "Total prompt characters:",
        total_chars
    )

    print(
        "Approximate input tokens:",
        round(total_chars / 4)
    )

    output_dir = (
        ROOT_DIR / "results" / "prompts"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "sample_prompt.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            prompt,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    readable_path = (
        output_dir / "sample_prompt.txt"
    )

    with open(
        readable_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "SYSTEM PROMPT\n"
            + "=" * 70
            + "\n\n"
        )

        file.write(
            prompt["messages"][0]["content"]
        )

        file.write(
            "\n\nUSER PROMPT\n"
            + "=" * 70
            + "\n\n"
        )

        file.write(
            prompt["messages"][1]["content"]
        )

        file.write(
            "\n\nRESPONSE SCHEMA\n"
            + "=" * 70
            + "\n\n"
        )

        file.write(
            json.dumps(
                prompt["response_schema"],
                indent=4,
                ensure_ascii=False
            )
        )

    print("\nSaved JSON prompt to:", output_path)

    print("Saved readable prompt to:", readable_path)

    print("\nPROMPT GENERATION COMPLETED")


if __name__ == "__main__":
    main()