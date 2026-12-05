from pathlib import Path

import duckdb


ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data/exploration.duckdb"

con = duckdb.connect(str(DB_PATH))

con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")


def get_statistics(table_name):

    return con.execute(f"""
        SELECT
            COUNT(*) AS interactions,
            COUNT(DISTINCT user_id) AS users,
            COUNT(DISTINCT parent_asin) AS products
        FROM {table_name}
    """).fetchone()


def apply_k_core(min_user, min_product):

    print("\n" + "=" * 70)
    print(
        f"FILTERING: min_user={min_user}, "
        f"min_product={min_product}"
    )
    print("=" * 70)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE filtered AS
        SELECT *
        FROM train_unique
    """)

    iteration = 0

    while True:

        previous_count = get_statistics("filtered")[0]

        con.execute(f"""
            DELETE FROM filtered
            WHERE user_id IN (
                SELECT user_id
                FROM filtered
                GROUP BY user_id
                HAVING COUNT(*) < {min_user}
            )
        """)

        con.execute(f"""
            DELETE FROM filtered
            WHERE parent_asin IN (
                SELECT parent_asin
                FROM filtered
                GROUP BY parent_asin
                HAVING COUNT(*) < {min_product}
            )
        """)

        iteration += 1

        interactions, users, products = get_statistics(
            "filtered"
        )

        print(
            f"Iteration {iteration:2d} | "
            f"Interactions: {interactions:9,} | "
            f"Users: {users:7,} | "
            f"Products: {products:7,}"
        )

        if interactions == previous_count:
            break

    if users and products:

        density = interactions / (users * products)

        sparsity = 100 * (1 - density)

        print("\nFinal statistics:")
        print(f"Interactions: {interactions:,}")
        print(f"Users: {users:,}")
        print(f"Products: {products:,}")
        print(f"Interactions/user: {interactions/users:.2f}")
        print(f"Interactions/product: {interactions/products:.2f}")
        print(f"Sparsity: {sparsity:.6f}%")

        print("\nPositive feedback statistics:")

        result = con.execute("""
            SELECT
                COUNT(*) AS positive_interactions,
                COUNT(DISTINCT user_id) AS positive_users,
                COUNT(DISTINCT parent_asin) AS positive_products
            FROM filtered
            WHERE rating >= 4
        """).fetchdf()

        print(result.to_string(index=False))

        # Estimate users eligible for test evaluation.
        # Keep only products with positive training feedback.
        # Exclude products already seen before test.

        result = con.execute("""
            WITH eligible_users AS (
                SELECT DISTINCT user_id
                FROM filtered
                WHERE rating >= 4
            ),

            eligible_products AS (
                SELECT DISTINCT parent_asin
                FROM filtered
                WHERE rating >= 4
            )

            SELECT
                COUNT(DISTINCT t.user_id)
                    AS eligible_test_users,

                COUNT(
                    DISTINCT (t.user_id, t.parent_asin)
                ) AS relevant_test_pairs

            FROM interactions t

            JOIN eligible_users u
                ON t.user_id = u.user_id

            JOIN eligible_products p
                ON t.parent_asin = p.parent_asin

            WHERE t.timestamp >= ?
                AND t.rating >= 4

                AND NOT EXISTS (
                    SELECT 1
                    FROM interactions h
                    WHERE h.user_id = t.user_id
                        AND h.parent_asin = t.parent_asin
                        AND h.timestamp < ?
                )
        """, [test_cutoff, test_cutoff]).fetchdf()

        print("\nPreliminary test eligibility:")
        print(result.to_string(index=False))

    else:
        print("No interactions remaining.")


# Calculate temporal boundaries.

train_cutoff, test_cutoff = con.execute("""
    SELECT
        quantile_disc(timestamp, 0.70),
        quantile_disc(timestamp, 0.80)
    FROM interactions
""").fetchone()


print("\nTEMPORAL SPLIT BOUNDARIES")

result = con.execute("""
    SELECT
        epoch_ms(?) AS train_end,
        epoch_ms(?) AS test_start
""", [train_cutoff, test_cutoff]).fetchdf()

print(result.to_string(index=False))


# Deduplicate only within the training period.

con.execute("""
    CREATE OR REPLACE TEMP TABLE train_unique AS

    SELECT
        user_id,
        parent_asin,
        rating,
        timestamp

    FROM interactions

    WHERE timestamp < ?

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY user_id, parent_asin
        ORDER BY timestamp DESC, rating DESC
    ) = 1
""", [train_cutoff])


interactions, users, products = get_statistics(
    "train_unique"
)

print("\nTRAIN BEFORE FILTERING")
print(f"Interactions: {interactions:,}")
print(f"Users: {users:,}")
print(f"Products: {products:,}")


# Compare filtering configurations.

apply_k_core(5, 5)
apply_k_core(10, 5)
apply_k_core(10, 10)


con.close()