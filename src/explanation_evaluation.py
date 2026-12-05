import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

INPUT_PATH = (
    ROOT_DIR / "results/test/test_recommendations.jsonl"
)

OUTPUT_DIR = (
    ROOT_DIR / "results/explanation_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANNOTATIONS_PATH = (
    OUTPUT_DIR / "explanation_annotations.csv"
)

SEED = CONFIG["project"]["random_seed"]

SAMPLE_SIZE = CONFIG["evaluation"][
    "manual_explanation_samples"
]


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["prepare", "evaluate"],
        default="prepare"
    )

    return parser.parse_args()


def load_records():

    records = {}

    with open(INPUT_PATH, encoding="utf-8") as file:

        for line in file:

            if line.strip():

                record = json.loads(line)

                if record["stage"] != "test":

                    raise ValueError(
                        "Unexpected evaluation stage."
                    )

                records[record["user_id"]] = record

    return records


def collect_explanations(records):

    rows = []

    for user_id in sorted(records):

        record = records[user_id]

        profile = record["user_profile"]

        candidate_lookup = {
            item["parent_asin"]: item
            for item in record["hybrid_ranking"]
        }

        for item in record["hybrid_recommendations"]:

            product_id = item["parent_asin"]

            candidate = candidate_lookup[product_id]

            catalog_data = {
                field: candidate[field]

                for field in (
                    "title",
                    "categories",
                    "features",
                    "description",
                    "store"
                )

                if field in candidate
            }

            rows.append({

                "user_id": user_id,

                "parent_asin": product_id,

                "product_title": item["title"],

                "als_rank": item["als_rank"],

                "hybrid_rank": item["hybrid_rank"],

                "explanation": item["explanation"],

                "explanation_source": item[
                    "explanation_source"
                ],

                "user_profile": json.dumps(
                    profile,
                    ensure_ascii=False
                ),

                "catalog_data": json.dumps(
                    catalog_data,
                    ensure_ascii=False
                ),

                "history_evidence": json.dumps(
                    item["history_evidence"],
                    ensure_ascii=False
                ),

                "catalog_evidence": json.dumps(
                    item["catalog_evidence"],
                    ensure_ascii=False
                ),

                "connection_strength": item[
                    "connection_strength"
                ]
            })

    return pd.DataFrame(rows)


def prepare_annotations():

    if ANNOTATIONS_PATH.exists():

        raise FileExistsError(
            "Annotations already exist. "
            "Existing manual work will not be overwritten."
        )

    records = load_records()

    explanations = collect_explanations(records)

    expected_users = CONFIG["evaluation"][
        "max_test_users"
    ]

    expected_count = (
        expected_users
        * CONFIG["recommendation"]["final_count"]
    )

    if len(records) != expected_users:

        raise ValueError(
            f"Expected {expected_users} users, "
            f"found {len(records)}."
        )

    if len(explanations) != expected_count:

        raise ValueError(
            f"Expected {expected_count} explanations, "
            f"found {len(explanations)}."
        )

    if explanations.duplicated(
        ["user_id", "parent_asin"]
    ).any():

        raise ValueError(
            "Duplicate user-product explanations."
        )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(explanations),
        size=min(SAMPLE_SIZE, len(explanations)),
        replace=False
    )

    sample = explanations.iloc[
        indices
    ].copy().reset_index(drop=True)

    sample.insert(
        0,
        "annotation_id",
        range(1, len(sample) + 1)
    )

    sample["relevance_score"] = ""

    sample["supported_claims"] = ""

    sample["unsupported_claims"] = ""

    sample["notes"] = ""

    sample.to_csv(
        ANNOTATIONS_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nEXPLANATION ANNOTATION SAMPLE")

    print("Available explanations:", len(explanations))

    print("Sampled explanations:", len(sample))

    print("Random seed:", SEED)

    print(
        "Unique sampled users:",
        sample["user_id"].nunique()
    )

    print("\nSaved to:", ANNOTATIONS_PATH)


def validate_annotations(data):

    required = [
        "relevance_score",
        "supported_claims",
        "unsupported_claims"
    ]

    for column in required:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        if data[column].isna().any():

            raise ValueError(
                f"Incomplete annotations: {column}"
            )

        if not np.isfinite(data[column]).all():

            raise ValueError(
                f"Non-finite values: {column}"
            )

        if (data[column] % 1 != 0).any():

            raise ValueError(
                f"Expected integer values: {column}"
            )

    if not data["relevance_score"].between(
        1, 5
    ).all():

        raise ValueError(
            "Relevance scores must be between 1 and 5."
        )

    for column in (
        "supported_claims",
        "unsupported_claims"
    ):

        if (data[column] < 0).any():

            raise ValueError(
                f"Negative claim count: {column}"
            )

    return data


def evaluate_annotations():

    data = pd.read_csv(ANNOTATIONS_PATH)

    if len(data) != SAMPLE_SIZE:

        raise ValueError(
            "Unexpected number of annotated explanations."
        )

    if data["annotation_id"].duplicated().any():

        raise ValueError(
            "Duplicate annotation identifiers."
        )

    data = validate_annotations(data)

    data["total_claims"] = (

        data["supported_claims"]

        + data["unsupported_claims"]
    )

    denominator = data["total_claims"].replace(
        0, np.nan
    )

    data["faithfulness"] = (

        data["supported_claims"]

        / denominator
    )

    data["hallucination_rate"] = (

        data["unsupported_claims"]

        / denominator
    )

    data["contains_hallucination"] = (

        data["unsupported_claims"] > 0
    )

    supported = int(
        data["supported_claims"].sum()
    )

    unsupported = int(
        data["unsupported_claims"].sum()
    )

    total_claims = supported + unsupported

    with_claims = data[
        data["total_claims"] > 0
    ]

    summary = {

        "evaluated_explanations": len(data),

        "mean_relevance_score": float(
            data["relevance_score"].mean()
        ),

        "median_relevance_score": float(
            data["relevance_score"].median()
        ),

        "relevance_distribution": {

            str(score): int(
                (data["relevance_score"] == score).sum()
            )

            for score in range(1, 6)
        },

        "supported_claims": supported,

        "unsupported_claims": unsupported,

        "total_claims": total_claims,

        "faithfulness_micro": (
            supported / total_claims
            if total_claims else None
        ),

        "hallucination_rate_micro": (
            unsupported / total_claims
            if total_claims else None
        ),

        "faithfulness_macro": (
            float(with_claims["faithfulness"].mean())
            if not with_claims.empty else None
        ),

        "hallucination_rate_macro": (
            float(
                with_claims["hallucination_rate"].mean()
            )
            if not with_claims.empty else None
        ),

        "explanations_with_hallucinations": int(
            data["contains_hallucination"].sum()
        ),

        "explanation_hallucination_rate": float(
            data["contains_hallucination"].mean()
        ),

        "explanations_without_verifiable_claims": int(
            (data["total_claims"] == 0).sum()
        )
    }

    data.to_csv(
        OUTPUT_DIR / "explanation_user_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        OUTPUT_DIR / "explanation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nEXPLANATION EVALUATION RESULTS")

    print(json.dumps(
        summary,
        indent=4
    ))

    print("\nResults saved to:", OUTPUT_DIR)


def main():

    args = parse_arguments()

    if args.mode == "prepare":

        prepare_annotations()

    else:

        evaluate_annotations()


if __name__ == "__main__":

    main()