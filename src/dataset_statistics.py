from pathlib import Path

import duckdb


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"

REVIEWS_PATH = (
    RAW_DIR / "Musical_Instruments.jsonl"
).as_posix()

METADATA_PATH = (
    RAW_DIR / "meta_Musical_Instruments.jsonl"
).as_posix()

DB_PATH = ROOT_DIR / "data" / "exploration.duckdb"

con = duckdb.connect(str(DB_PATH))

con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")


def show(title, query):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    result = con.execute(query).fetchdf()
    print(result.to_string(index=False))


# Load only the fields needed for initial statistics

con.execute(f"""
    CREATE OR REPLACE TABLE interactions AS
    SELECT
        user_id,
        parent_asin,
        rating,
        timestamp
    FROM read_json(
        '{REVIEWS_PATH}',
        format = 'newline_delimited',
        columns = {{
            'user_id': 'VARCHAR',
            'parent_asin': 'VARCHAR',
            'rating': 'DOUBLE',
            'timestamp': 'BIGINT'
        }}
    )
""")


# General statistics

show(
    "GENERAL DATASET STATISTICS",
    """
    SELECT
        COUNT(*) AS total_reviews,
        COUNT(DISTINCT user_id) AS total_users,
        COUNT(DISTINCT parent_asin) AS total_products,
        ROUND(AVG(rating), 2) AS average_rating
    FROM interactions
    """
)


# Rating distribution

show(
    "RATING DISTRIBUTION",
    """
    SELECT
        rating,
        COUNT(*) AS total,
        ROUND(
            100.0 * COUNT(*) /
            SUM(COUNT(*)) OVER (),
            2
        ) AS percentage
    FROM interactions
    GROUP BY rating
    ORDER BY rating
    """
)


# Interactions per user

show(
    "USER ACTIVITY DISTRIBUTION",
    """
    WITH user_counts AS (
        SELECT
            user_id,
            COUNT(DISTINCT parent_asin) AS n
        FROM interactions
        GROUP BY user_id
    )
    SELECT
        COUNT(*) AS total_users,
        COUNT(*) FILTER (WHERE n >= 2) AS users_min_2,
        COUNT(*) FILTER (WHERE n >= 5) AS users_min_5,
        COUNT(*) FILTER (WHERE n >= 10) AS users_min_10,
        COUNT(*) FILTER (WHERE n >= 20) AS users_min_20,
        MAX(n) AS max_interactions,
        ROUND(AVG(n), 2) AS avg_interactions
    FROM user_counts
    """
)


# Interactions per product

show(
    "PRODUCT ACTIVITY DISTRIBUTION",
    """
    WITH product_counts AS (
        SELECT
            parent_asin,
            COUNT(DISTINCT user_id) AS n
        FROM interactions
        GROUP BY parent_asin
    )
    SELECT
        COUNT(*) AS total_products,
        COUNT(*) FILTER (WHERE n >= 5) AS products_min_5,
        COUNT(*) FILTER (WHERE n >= 10) AS products_min_10,
        COUNT(*) FILTER (WHERE n >= 20) AS products_min_20,
        MAX(n) AS max_interactions,
        ROUND(AVG(n), 2) AS avg_interactions
    FROM product_counts
    """
)


# Matrix sparsity

show(
    "USER-ITEM MATRIX SPARSITY",
    """
    WITH stats AS (
        SELECT
            COUNT(
                DISTINCT (user_id, parent_asin)
            ) AS interactions,
            COUNT(DISTINCT user_id) AS users,
            COUNT(DISTINCT parent_asin) AS products
        FROM interactions
    )
    SELECT
        interactions,
        users,
        products,
        ROUND(
            100.0 * (
                1.0 - interactions /
                (1.0 * users * products)
            ),
            6
        ) AS sparsity_percentage
    FROM stats
    """
)


# Time range

show(
    "TEMPORAL DISTRIBUTION",
    """
    SELECT
        MIN(epoch_ms(timestamp)) AS first_review,
        MAX(epoch_ms(timestamp)) AS last_review
    FROM interactions
    """
)


# Null values

show(
    "MISSING VALUES",
    """
    SELECT
        COUNT(*) FILTER (
            WHERE user_id IS NULL
        ) AS missing_user_id,

        COUNT(*) FILTER (
            WHERE parent_asin IS NULL
        ) AS missing_product_id,

        COUNT(*) FILTER (
            WHERE rating IS NULL
        ) AS missing_rating,

        COUNT(*) FILTER (
            WHERE timestamp IS NULL
        ) AS missing_timestamp

    FROM interactions
    """
)

con.close()