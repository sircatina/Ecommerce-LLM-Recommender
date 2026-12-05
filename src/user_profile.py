import html
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]
LLM_CONFIG = CONFIG["llm"]

MAX_HISTORY_ITEMS = LLM_CONFIG["max_history_items"]
MAX_POSITIVE_ITEMS = LLM_CONFIG["max_positive_items"]
MAX_NEGATIVE_ITEMS = LLM_CONFIG["max_negative_items"]
MAX_NEUTRAL_ITEMS = LLM_CONFIG["max_neutral_items"]

MAX_REVIEW_CHARS = LLM_CONFIG["max_review_chars"]
MAX_REVIEW_TITLE_CHARS = LLM_CONFIG["max_review_title_chars"]
MAX_PRODUCT_TITLE_CHARS = LLM_CONFIG["max_product_title_chars"]
MAX_CATEGORY_PREFERENCES = LLM_CONFIG["max_category_preferences"]


def clean_text(value, max_chars=None):
    """
    Clean text without introducing new information.
    """

    if value is None:
        return ""

    if not isinstance(value, str):

        if pd.isna(value):
            return ""

        value = str(value)

    # Decode HTML entities.
    text = html.unescape(value)

    # Remove HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    # Truncate long texts.
    if max_chars is not None and len(text) > max_chars:

        text = text[:max_chars].rsplit(" ", 1)[0]

        if not text:
            text = str(value)[:max_chars]

        text = text.rstrip() + "..."

    return text


def normalize_list(value):
    """
    Convert catalog arrays to standard Python lists.
    """

    if value is None:
        return []

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, (list, tuple)):
        return []

    result = []

    for item in value:

        if isinstance(item, str):

            cleaned = clean_text(item)

            if cleaned:
                result.append(cleaned)

    return result


def rating_to_sentiment(rating):
    """
    Convert explicit ratings into feedback categories.
    """

    if rating >= 4:
        return "positive"

    if rating <= 2:
        return "negative"

    return "neutral"


def timestamp_to_date(timestamp):
    """
    Convert Unix milliseconds to a UTC calendar date.
    """

    return pd.to_datetime(
        timestamp,
        unit="ms",
        utc=True
    ).strftime("%Y-%m-%d")


class UserProfileBuilder:

    def __init__(self, stage="validation"):

        if stage not in ("validation", "test"):

            raise ValueError(
                "Stage must be 'validation' or 'test'."
            )

        self.stage = stage

        print(
            f"\nLOADING USER PROFILE DATA ({stage})"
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

        train_history = pd.read_parquet(
            PROCESSED_DIR / "user_history_train.parquet"
        )

        # Use only information available before validation.
        # For test, validation history is also available.

        if stage == "test":

            validation_history = pd.read_parquet(
                PROCESSED_DIR /
                "user_history_validation.parquet"
            )

            self.history = pd.concat(
                [
                    train_history,
                    validation_history
                ],
                ignore_index=True
            )

        else:

            self.history = train_history

        self.history = self.history.sort_values(
            by=[
                "timestamp",
                "parent_asin",
                "asin",
                "rating",
                "review_title",
                "review_text"
            ],
            ascending=[
                False,
                True,
                True,
                False,
                True,
                True
            ],
            kind="stable"
        )

        # Build a lookup for fast access to user history.
        self.user_groups = self.history.groupby(
            "user_id",
            sort=False
        )

        print(
            f"Catalog products: {len(self.catalog):,}"
        )

        print(
            f"History interactions: {len(self.history):,}"
        )

        print(
            f"Available users: {self.user_groups.ngroups:,}"
        )


    def get_user_history(self, user_id):

        if user_id not in self.user_groups.groups:

            raise ValueError(
                f"Unknown user: {user_id}"
            )

        return self.user_groups.get_group(
            user_id
        ).copy()


    def get_product_metadata(self, product_id):

        if product_id not in self.catalog.index:

            raise ValueError(
                f"Product not found in catalog: {product_id}"
            )

        product = self.catalog.loc[product_id]

        return {
            "title": clean_text(
                product["title"],
                MAX_PRODUCT_TITLE_CHARS
            ),
            "main_category": clean_text(
                product["main_category"]
            ),
            "categories": normalize_list(
                product["categories"]
            ),
            "store": clean_text(
                product["store"]
            )
        }


    def get_category_statistics(self, history):

        """
        Count reviewed products by category and feedback.
        """

        positive_categories = Counter()
        negative_categories = Counter()
        neutral_categories = Counter()

        for row in history.itertuples(index=False):

            metadata = self.get_product_metadata(
                row.parent_asin
            )

            categories = metadata["categories"]

            # Use the first meaningful subcategory.
            # Example:
            # Musical Instruments -> Guitars

            if len(categories) >= 2:

                category = categories[1]

            elif categories:

                category = categories[0]

            else:

                category = metadata["main_category"]

            if not category:
                continue

            sentiment = rating_to_sentiment(
                row.rating
            )

            if sentiment == "positive":

                positive_categories[category] += 1

            elif sentiment == "negative":

                negative_categories[category] += 1

            else:

                neutral_categories[category] += 1

        def format_categories(counter):

            ordered = sorted(
                counter.items(),
                key=lambda item: (
                    -item[1],
                    item[0]
                )
            )

            return [
                {
                    "category": category,
                    "review_count": int(count)
                }
                for category, count in ordered[
                    :MAX_CATEGORY_PREFERENCES
                ]
            ]

        return {
            "positively_reviewed_categories":
                format_categories(positive_categories),

            "negatively_reviewed_categories":
                format_categories(negative_categories),

            "neutrally_reviewed_categories":
                format_categories(neutral_categories)
        }


    def select_history(self, history):

        """
        Select representative recent interactions.

        Keep at most one interaction per parent_asin.
        """

        unique_history = history.drop_duplicates(
            subset=["parent_asin"],
            keep="first"
        )

        positive = unique_history[
            unique_history["rating"] >= 4
        ].head(MAX_POSITIVE_ITEMS)

        negative = unique_history[
            unique_history["rating"] <= 2
        ].head(MAX_NEGATIVE_ITEMS)

        neutral = unique_history[
            unique_history["rating"] == 3
        ].head(MAX_NEUTRAL_ITEMS)

        selected = pd.concat([
            positive,
            negative,
            neutral
        ])

        # Fill unused positions with other recent interactions.

        remaining_count = (
            MAX_HISTORY_ITEMS - len(selected)
        )

        if remaining_count > 0:

            remaining = unique_history[
                ~unique_history["parent_asin"].isin(
                    selected["parent_asin"]
                )
            ]

            selected = pd.concat([
                selected,
                remaining.head(remaining_count)
            ])

        selected = selected.sort_values(
            by=["timestamp", "parent_asin"],
            ascending=[False, True],
            kind="stable"
        ).head(MAX_HISTORY_ITEMS)

        return selected


    def format_interaction(self, row):

        metadata = self.get_product_metadata(
            row.parent_asin
        )

        interaction = {
            "parent_asin": row.parent_asin,
            "product_title": metadata["title"],
            "rating": float(row.rating),
            "sentiment": rating_to_sentiment(
                row.rating
            ),
            "review_date": timestamp_to_date(
                row.timestamp
            ),
            "categories": metadata["categories"],
            "review_title": clean_text(
                row.review_title,
                MAX_REVIEW_TITLE_CHARS
            ),
            "review_text": clean_text(
                row.review_text,
                MAX_REVIEW_CHARS
            )
        }

        if metadata["store"]:

            interaction["store"] = metadata["store"]

        return interaction


    def build_profile(self, user_id):

        history = self.get_user_history(
            user_id
        )

        # Use the most recent review per product
        # for preference statistics.

        unique_history = history.drop_duplicates(
            subset=["parent_asin"],
            keep="first"
        )

        selected = self.select_history(
            history
        )

        interactions = [
            self.format_interaction(row)
            for row in selected.itertuples(index=False)
        ]

        rating_distribution = {
            str(rating): int(
                (unique_history["rating"] == rating).sum()
            )
            for rating in range(1, 6)
        }

        profile = {
            "user_id": user_id,

            "stage": self.stage,

            "statistics": {
                "total_reviews": int(len(history)),

                "unique_reviewed_products": int(
                    len(unique_history)
                ),

                "average_rating": round(
                    float(unique_history["rating"].mean()),
                    3
                ),

                "positive_products": int(
                    (unique_history["rating"] >= 4).sum()
                ),

                "negative_products": int(
                    (unique_history["rating"] <= 2).sum()
                ),

                "neutral_products": int(
                    (unique_history["rating"] == 3).sum()
                ),

                "rating_distribution": rating_distribution
            },

            "category_statistics":
                self.get_category_statistics(
                    unique_history
                ),

            "selected_history_count": len(interactions),

            "history": interactions
        }

        # Integrity checks.

        assert len(interactions) <= MAX_HISTORY_ITEMS

        assert len({
            item["parent_asin"]
            for item in interactions
        }) == len(interactions)

        assert (
            profile["statistics"]["positive_products"]
            + profile["statistics"]["negative_products"]
            + profile["statistics"]["neutral_products"]
            == len(unique_history)
        )

        return profile


def main():

    builder = UserProfileBuilder(
        stage="validation"
    )

    # Same example user used during baseline development.

    user_id = "AEEVZJ5JMRYIB2ULMSEQ7T266OWQ"

    profile = builder.build_profile(
        user_id
    )

    print("\n" + "=" * 70)
    print("GENERATED USER PROFILE")
    print("=" * 70)

    print(
        json.dumps(
            profile,
            indent=4,
            ensure_ascii=False
        )
    )

    output_dir = (
        ROOT_DIR / "results" / "profiles"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "sample_user_profile.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            profile,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nPROFILE SUMMARY")

    print(
        "Total reviews:",
        profile["statistics"]["total_reviews"]
    )

    print(
        "Selected interactions:",
        profile["selected_history_count"]
    )

    print(
        "Profile size:",
        len(json.dumps(profile, ensure_ascii=False)),
        "characters"
    )

    print(
        "\nProfile saved to:",
        output_path
    )

    print("\nUSER PROFILE GENERATION COMPLETED")


if __name__ == "__main__":
    main()