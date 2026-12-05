import math


def validate_inputs(recommended, k):

    if k <= 0:
        raise ValueError("K must be positive")

    if len(recommended) != len(set(recommended)):
        raise ValueError("Duplicate recommendations")


def precision_at_k(recommended, relevant, k):

    validate_inputs(recommended, k)

    relevant = set(relevant)

    top_k = recommended[:k]

    hits = len(set(top_k) & relevant)

    return hits / k


def recall_at_k(recommended, relevant, k):

    validate_inputs(recommended, k)

    relevant = set(relevant)

    if not relevant:
        return 0.0

    top_k = recommended[:k]

    hits = len(set(top_k) & relevant)

    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):

    validate_inputs(recommended, k)

    relevant = set(relevant)

    if not relevant:
        return 0.0

    top_k = recommended[:k]

    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, item in enumerate(top_k)
        if item in relevant
    )

    ideal_hits = min(k, len(relevant))

    idcg = sum(
        1.0 / math.log2(i + 2)
        for i in range(ideal_hits)
    )

    return dcg / idcg if idcg else 0.0


def hit_rate_at_k(recommended, relevant, k):

    validate_inputs(recommended, k)

    hits = set(recommended[:k]) & set(relevant)

    return float(bool(hits))


def evaluate_ranking(
    recommended,
    relevant,
    k_values=(5, 10)
):

    results = {}

    for k in k_values:

        results[f"precision@{k}"] = precision_at_k(
            recommended, relevant, k
        )

        results[f"recall@{k}"] = recall_at_k(
            recommended, relevant, k
        )

        results[f"ndcg@{k}"] = ndcg_at_k(
            recommended, relevant, k
        )

        results[f"hit_rate@{k}"] = hit_rate_at_k(
            recommended, relevant, k
        )

    return results