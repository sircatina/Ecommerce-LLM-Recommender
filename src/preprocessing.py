import json
from pathlib import Path
from datetime import datetime, timezone

import duckdb
import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

RAW_DIR = ROOT_DIR / CONFIG["dataset"]["raw_dir"]
PROCESSED_DIR = ROOT_DIR / CONFIG["dataset"]["processed_dir"]

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY = CONFIG["dataset"]["category"]

REVIEWS_PATH = RAW_DIR / f"{CATEGORY}.jsonl"
METADATA_PATH = RAW_DIR / f"meta_{CATEGORY}.jsonl"

DB_PATH = ROOT_DIR / "data/preprocessing.duckdb"

MIN_USER = CONFIG["preprocessing"]["min_user_interactions"]
MIN_PRODUCT = CONFIG["preprocessing"]["min_product_interactions"]
POSITIVE_THRESHOLD = CONFIG["preprocessing"]["positive_rating_threshold"]

TRAIN_RATIO = CONFIG["split"]["train_ratio"]
VAL_RATIO = CONFIG["split"]["validation_ratio"]


con = duckdb.connect(str(DB_PATH))

con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")


def sql_path(path):
    return path.as_posix().replace("'", "''")


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def get_statistics(table_name):

    row = con.execute(f"""
        SELECT
            COUNT(*) AS interactions,
            COUNT(DISTINCT user_id) AS users,
            COUNT(DISTINCT parent_asin) AS products
        FROM {table_name}
    """).fetchone()

    interactions, users, products = row

    return {
        "interactions": interactions,
        "users": users,
        "products": products,
        "sparsity_percentage": (
            100 * (1 - interactions / (users * products))
            if users and products else None
        )
    }


def save_parquet(table_name, filename):

    output_path = PROCESSED_DIR / filename

    con.execute(f"""
        COPY {table_name}
        TO '{sql_path(output_path)}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print(
        f"Saved: {filename} | "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )
def load_catalog():

    print_section("LOADING PRODUCT CATALOG")

    con.execute(f"""
        CREATE OR REPLACE TABLE catalog_raw AS

        SELECT
            parent_asin,
            title,
            main_category,
            categories,
            description,
            features,
            details,
            price,
            store,

            COALESCE(
                list_extract(images, 1).large,
                list_extract(images, 1).thumb
            ) AS image_url

        FROM read_json(
            '{sql_path(METADATA_PATH)}',
            format = 'newline_delimited',

            columns = {{
                'parent_asin': 'VARCHAR',
                'title': 'VARCHAR',
                'main_category': 'VARCHAR',
                'categories': 'VARCHAR[]',
                'description': 'VARCHAR[]',
                'features': 'VARCHAR[]',
                'details': 'JSON',
                'price': 'JSON',
                'store': 'VARCHAR',
                'images': 'STRUCT(
                    thumb VARCHAR,
                    large VARCHAR,
                    variant VARCHAR,
                    hi_res VARCHAR
                )[]'
            }}
        )

        WHERE parent_asin IS NOT NULL
            AND TRIM(parent_asin) <> ''
    """)

    con.execute("""
        CREATE OR REPLACE TABLE catalog_clean AS

        SELECT
            parent_asin,
            TRIM(title) AS title,
            main_category,
            categories,
            description,
            features,
            details,
            TRY_CAST(price AS DOUBLE) AS price,
            store,
            image_url

        FROM catalog_raw

        WHERE title IS NOT NULL
            AND TRIM(title) <> ''

        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY parent_asin
            ORDER BY title
        ) = 1
    """)

    count = con.execute("""
        SELECT COUNT(*)
        FROM catalog_clean
    """).fetchone()[0]

    print(f"Valid catalog products: {count:,}")

def load_reviews():

    print_section("LOADING AND CLEANING REVIEWS")

    con.execute(f"""
        CREATE OR REPLACE TABLE reviews_clean AS

        SELECT DISTINCT
            r.user_id,
            r.parent_asin,
            r.asin,
            r.rating,
            r.timestamp,
            r.title AS review_title,
            r.text AS review_text,
            r.verified_purchase,
            r.helpful_vote

        FROM read_json(
            '{sql_path(REVIEWS_PATH)}',
            format = 'newline_delimited',

            columns = {{
                'user_id': 'VARCHAR',
                'parent_asin': 'VARCHAR',
                'asin': 'VARCHAR',
                'rating': 'DOUBLE',
                'timestamp': 'BIGINT',
                'title': 'VARCHAR',
                'text': 'VARCHAR',
                'verified_purchase': 'BOOLEAN',
                'helpful_vote': 'BIGINT'
            }}
        ) r

        INNER JOIN catalog_clean c
            ON r.parent_asin = c.parent_asin

        WHERE r.user_id IS NOT NULL
            AND TRIM(r.user_id) <> ''
            AND r.rating IN (1, 2, 3, 4, 5)
            AND r.timestamp IS NOT NULL
            AND r.timestamp > 0
    """)

    print(get_statistics("reviews_clean"))

def temporal_split():

    print_section("TEMPORAL SPLIT")

    train_cutoff, test_cutoff = con.execute(f"""
        SELECT
            quantile_disc(timestamp, {TRAIN_RATIO}),
            quantile_disc(
                timestamp,
                {TRAIN_RATIO + VAL_RATIO}
            )
        FROM reviews_clean
    """).fetchone()

    con.execute("""
        CREATE OR REPLACE TABLE train_raw AS

        SELECT *
        FROM reviews_clean
        WHERE timestamp < ?
    """, [train_cutoff])

    con.execute("""
        CREATE OR REPLACE TABLE validation_raw AS

        SELECT *
        FROM reviews_clean
        WHERE timestamp >= ?
            AND timestamp < ?
    """, [train_cutoff, test_cutoff])

    con.execute("""
        CREATE OR REPLACE TABLE test_raw AS

        SELECT *
        FROM reviews_clean
        WHERE timestamp >= ?
    """, [test_cutoff])

    for table in [
        "train_raw",
        "validation_raw",
        "test_raw"
    ]:
        print(table, get_statistics(table))

    print(
        "Train cutoff:",
        datetime.fromtimestamp(
            train_cutoff / 1000,
            tz=timezone.utc
        )
    )

    print(
        "Test cutoff:",
        datetime.fromtimestamp(
            test_cutoff / 1000,
            tz=timezone.utc
        )
    )

    return train_cutoff, test_cutoff

def deduplicate_interactions(source, target):

    con.execute(f"""
        CREATE OR REPLACE TABLE {target} AS

        SELECT *

        FROM {source}

        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY user_id, parent_asin

            ORDER BY
                timestamp DESC,
                rating DESC,
                asin DESC,
                review_title DESC,
                review_text DESC
        ) = 1
    """)

def apply_k_core():

    print_section("ITERATIVE K-CORE FILTERING")

    con.execute("""
        CREATE OR REPLACE TABLE train_filtered AS
        SELECT *
        FROM train_unique
    """)

    iteration = 0

    while True:

        previous_count = con.execute("""
            SELECT COUNT(*)
            FROM train_filtered
        """).fetchone()[0]

        con.execute(f"""
            DELETE FROM train_filtered

            WHERE user_id IN (
                SELECT user_id
                FROM train_filtered
                GROUP BY user_id
                HAVING COUNT(*) < {MIN_USER}
            )
        """)

        con.execute(f"""
            DELETE FROM train_filtered

            WHERE parent_asin IN (
                SELECT parent_asin
                FROM train_filtered
                GROUP BY parent_asin
                HAVING COUNT(*) < {MIN_PRODUCT}
            )
        """)

        iteration += 1

        stats = get_statistics("train_filtered")

        print(
            f"Iteration {iteration:2d} | "
            f"Interactions: {stats['interactions']:,} | "
            f"Users: {stats['users']:,} | "
            f"Products: {stats['products']:,}"
        )

        if stats["interactions"] == previous_count:
            break

    if stats["interactions"] == 0:
        raise ValueError("K-core filtering removed all data")

    return stats

def prepare_als_data():

    print_section("PREPARING ALS TRAINING DATA")

    con.execute(f"""
        CREATE OR REPLACE TABLE train_als AS

        SELECT
            user_id,
            parent_asin,
            rating,
            timestamp,

            CASE
                WHEN rating = 5 THEN 2.0
                ELSE 1.0
            END AS weight

        FROM train_filtered

        WHERE rating >= {POSITIVE_THRESHOLD}
    """)

    con.execute("""
        CREATE OR REPLACE TABLE eligible_users AS

        SELECT DISTINCT user_id
        FROM train_als
    """)

    con.execute("""
        CREATE OR REPLACE TABLE eligible_products AS

        SELECT DISTINCT parent_asin
        FROM train_als
    """)

    print(get_statistics("train_als"))

def prepare_evaluation_data():

    print_section("PREPARING EVALUATION DATA")

    # Validation ground truth:
    # positive products not seen during train

    con.execute(f"""
        CREATE OR REPLACE TABLE validation_final AS

        SELECT
            v.user_id,
            v.parent_asin,
            v.rating,
            v.timestamp

        FROM validation_unique v

        INNER JOIN eligible_users u
            ON v.user_id = u.user_id

        INNER JOIN eligible_products p
            ON v.parent_asin = p.parent_asin

        WHERE v.rating >= {POSITIVE_THRESHOLD}

            AND NOT EXISTS (
                SELECT 1
                FROM train_raw h
                WHERE h.user_id = v.user_id
                    AND h.parent_asin = v.parent_asin
            )
    """)

    # Test ground truth:
    # positive products not seen before test

    con.execute(f"""
        CREATE OR REPLACE TABLE test_final AS

        SELECT
            t.user_id,
            t.parent_asin,
            t.rating,
            t.timestamp

        FROM test_unique t

        INNER JOIN eligible_users u
            ON t.user_id = u.user_id

        INNER JOIN eligible_products p
            ON t.parent_asin = p.parent_asin

        WHERE t.rating >= {POSITIVE_THRESHOLD}

            AND NOT EXISTS (
                SELECT 1
                FROM train_raw h
                WHERE h.user_id = t.user_id
                    AND h.parent_asin = t.parent_asin
            )

            AND NOT EXISTS (
                SELECT 1
                FROM validation_raw h
                WHERE h.user_id = t.user_id
                    AND h.parent_asin = t.parent_asin
            )
    """)

    print(
        "Validation:",
        get_statistics("validation_final")
    )

    print(
        "Test:",
        get_statistics("test_final")
    )

def prepare_llm_data():

    print_section("PREPARING LLM DATA")

    con.execute("""
        CREATE OR REPLACE TABLE user_history_train AS

        SELECT r.*

        FROM train_raw r

        INNER JOIN eligible_users u
            ON r.user_id = u.user_id
    """)

    con.execute("""
        CREATE OR REPLACE TABLE user_history_validation AS

        SELECT r.*

        FROM validation_raw r

        INNER JOIN eligible_users u
            ON r.user_id = u.user_id
    """)

    con.execute("""
        CREATE OR REPLACE TABLE catalog_final AS

        SELECT
            c.*,

            EXISTS (
                SELECT 1
                FROM eligible_products p
                WHERE p.parent_asin = c.parent_asin
            ) AS is_candidate

        FROM catalog_clean c

        WHERE EXISTS (
            SELECT 1
            FROM eligible_products p
            WHERE p.parent_asin = c.parent_asin
        )

        OR EXISTS (
            SELECT 1
            FROM user_history_train h
            WHERE h.parent_asin = c.parent_asin
        )

        OR EXISTS (
            SELECT 1
            FROM user_history_validation h
            WHERE h.parent_asin = c.parent_asin
        )
    """)

    print(
        "Train history:",
        get_statistics("user_history_train")
    )

    print(
        "Validation history:",
        get_statistics("user_history_validation")
    )

    count = con.execute("""
        SELECT COUNT(*)
        FROM catalog_final
    """).fetchone()[0]

    print(f"Catalog products: {count:,}")

def validate_data(train_cutoff, test_cutoff):

    print_section("DATA INTEGRITY CHECKS")

    checks = {

        "Train contains future interactions": f"""
            SELECT COUNT(*)
            FROM train_als
            WHERE timestamp >= {train_cutoff}
        """,

        "Validation outside its time interval": f"""
            SELECT COUNT(*)
            FROM validation_final
            WHERE timestamp < {train_cutoff}
                OR timestamp >= {test_cutoff}
        """,

        "Test contains historical interactions": f"""
            SELECT COUNT(*)
            FROM test_final
            WHERE timestamp < {test_cutoff}
        """,

        "Duplicate training pairs": """
            SELECT COUNT(*) FROM (
                SELECT user_id, parent_asin
                FROM train_als
                GROUP BY user_id, parent_asin
                HAVING COUNT(*) > 1
            )
        """,

        "Users violating K-core": f"""
            SELECT COUNT(*) FROM (
                SELECT user_id
                FROM train_filtered
                GROUP BY user_id
                HAVING COUNT(*) < {MIN_USER}
            )
        """,

        "Products violating K-core": f"""
            SELECT COUNT(*) FROM (
                SELECT parent_asin
                FROM train_filtered
                GROUP BY parent_asin
                HAVING COUNT(*) < {MIN_PRODUCT}
            )
        """,

        "Test products seen before test": """
            SELECT COUNT(*)
            FROM test_final t

            WHERE EXISTS (
                SELECT 1
                FROM reviews_clean h
                WHERE h.user_id = t.user_id
                    AND h.parent_asin = t.parent_asin
                    AND h.timestamp < (
                        SELECT MIN(timestamp)
                        FROM test_raw
                    )
            )
        """
    }

    for name, query in checks.items():

        count = con.execute(query).fetchone()[0]

        status = "PASS" if count == 0 else "FAIL"

        print(f"[{status}] {name}: {count}")

        if count != 0:
            raise ValueError(f"Validation failed: {name}")


def main():

    try:

        load_catalog()

        load_reviews()

        train_cutoff, test_cutoff = temporal_split()

        deduplicate_interactions(
            "train_raw",
            "train_unique"
        )

        deduplicate_interactions(
            "validation_raw",
            "validation_unique"
        )

        deduplicate_interactions(
            "test_raw",
            "test_unique"
        )

        core_stats = apply_k_core()

        prepare_als_data()

        prepare_evaluation_data()

        prepare_llm_data()

        validate_data(train_cutoff, test_cutoff)

        print_section("EXPORTING PROCESSED DATA")

        save_parquet(
            "train_filtered",
            "train.parquet"
        )

        save_parquet(
            "train_als",
            "train_als.parquet"
        )

        save_parquet(
            "validation_final",
            "validation.parquet"
        )

        save_parquet(
            "test_final",
            "test.parquet"
        )

        save_parquet(
            "catalog_final",
            "catalog.parquet"
        )

        save_parquet(
            "user_history_train",
            "user_history_train.parquet"
        )

        save_parquet(
            "user_history_validation",
            "user_history_validation.parquet"
        )

        statistics = {

            "dataset": CATEGORY,

            "train_cutoff": train_cutoff,

            "test_cutoff": test_cutoff,

            "clean_reviews": get_statistics(
                "reviews_clean"
            ),

            "train_before_filtering": get_statistics(
                "train_unique"
            ),

            "k_core": core_stats,

            "als_training": get_statistics(
                "train_als"
            ),

            "validation": get_statistics(
                "validation_final"
            ),

            "test": get_statistics(
                "test_final"
            )
        }

        stats_path = (
            PROCESSED_DIR /
            "preprocessing_statistics.json"
        )

        with open(
            stats_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                statistics,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(f"Saved: {stats_path.name}")

        print_section("PREPROCESSING COMPLETED")

    finally:

        con.close()


if __name__ == "__main__":
    main()
