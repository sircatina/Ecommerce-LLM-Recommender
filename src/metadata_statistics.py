import json
from pathlib import Path
from collections import Counter

import duckdb
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    ROOT_DIR / "data/raw/meta_Musical_Instruments.jsonl"
)

DB_PATH = ROOT_DIR / "data/exploration.duckdb"

FIELDS = [
    "parent_asin",
    "title",
    "main_category",
    "categories",
    "description",
    "features",
    "details",
    "price",
    "store",
    "images"
]


def is_missing(value):
    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip()

    if isinstance(value, (list, dict)):
        return len(value) == 0

    return False


def main():

    total_products = 0
    missing_fields = Counter()
    subcategories = Counter()
    product_ids = set()

    duplicate_ids = 0

    description_words = 0
    feature_words = 0

    with open(METADATA_PATH, encoding="utf-8") as file:

        for line in tqdm(file, desc="Analyzing metadata"):

            product = json.loads(line)
            total_products += 1

            product_id = product.get("parent_asin")

            if product_id:
                if product_id in product_ids:
                    duplicate_ids += 1

                product_ids.add(product_id)

            for field in FIELDS:

                if is_missing(product.get(field)):
                    missing_fields[field] += 1

            categories = product.get("categories") or []

            if len(categories) >= 2:
                subcategories[categories[1]] += 1

            description = product.get("description") or []
            features = product.get("features") or []

            description_words += len(
                " ".join(map(str, description)).split()
            )

            feature_words += len(
                " ".join(map(str, features)).split()
            )

    print("\n" + "=" * 70)
    print("GENERAL METADATA STATISTICS")
    print("=" * 70)

    print(f"Metadata records: {total_products:,}")
    print(f"Unique product IDs: {len(product_ids):,}")
    print(f"Repeated product IDs: {duplicate_ids:,}")

    print("\n" + "=" * 70)
    print("FIELD COMPLETENESS")
    print("=" * 70)

    for field in FIELDS:

        missing = missing_fields[field]
        available = total_products - missing

        percentage = 100 * available / total_products

        print(
            f"{field:20} "
            f"Available: {available:8,} "
            f"Missing: {missing:8,} "
            f"Coverage: {percentage:6.2f}%"
        )

    print("\n" + "=" * 70)
    print("TOP PRODUCT SUBCATEGORIES")
    print("=" * 70)

    for category, count in subcategories.most_common(20):
        print(f"{category:45} {count:,}")

    print("\n" + "=" * 70)
    print("TEXTUAL INFORMATION")
    print("=" * 70)

    print(
        "Average description words:",
        round(description_words / total_products, 2)
    )

    print(
        "Average feature words:",
        round(feature_words / total_products, 2)
    )

    # Check catalog coverage

    con = duckdb.connect(str(DB_PATH))

    reviewed_products = {
        row[0]
        for row in con.execute("""
            SELECT DISTINCT parent_asin
            FROM interactions
        """).fetchall()
    }

    con.close()

    matched_products = reviewed_products & product_ids
    unmatched_products = reviewed_products - product_ids

    print("\n" + "=" * 70)
    print("REVIEWS - METADATA COVERAGE")
    print("=" * 70)

    print(f"Reviewed products: {len(reviewed_products):,}")
    print(f"Matched products: {len(matched_products):,}")
    print(f"Unmatched products: {len(unmatched_products):,}")

    print(
        "Catalog coverage:",
        round(
            100 * len(matched_products)
            / len(reviewed_products),
            2
        ),
        "%"
    )


if __name__ == "__main__":
    main()