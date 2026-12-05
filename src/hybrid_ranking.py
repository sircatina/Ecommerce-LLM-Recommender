import math


def build_hybrid_ranking(
    scored_candidates,
    llm_weight=0.5
):

    if not 0 <= llm_weight <= 1:

        raise ValueError(
            "LLM weight must be between 0 and 1."
        )

    if not scored_candidates:

        raise ValueError("Empty candidate list.")

    product_ids = [
        item["parent_asin"]
        for item in scored_candidates
    ]

    if len(set(product_ids)) != len(product_ids):

        raise ValueError("Duplicate candidates.")

    als_scores = [
        float(item["als_score"])
        for item in scored_candidates
    ]

    if not all(
        math.isfinite(score)
        for score in als_scores
    ):

        raise ValueError("Invalid ALS scores.")

    min_score = min(als_scores)

    max_score = max(als_scores)

    fallback_used = any(
        item["llm_score"] is None
        for item in scored_candidates
    )

    effective_weight = (
        0.0
        if fallback_used
        else llm_weight
    )

    ranking = []

    for product in scored_candidates:

        als_score = float(product["als_score"])

        if max_score > min_score:

            als_normalized = (
                (als_score - min_score)
                / (max_score - min_score)
            )

        else:

            als_normalized = 0.5

        llm_score = product["llm_score"]

        if llm_score is not None:

            if (
                type(llm_score) is not int
                or not 0 <= llm_score <= 10
            ):

                raise ValueError("Invalid LLM score.")

        llm_normalized = (
            llm_score / 10
            if llm_score is not None
            else None
        )

        if fallback_used:

            hybrid_score = als_normalized

        else:

            hybrid_score = (
                (1 - effective_weight) * als_normalized
                + effective_weight * llm_normalized
            )

        ranking.append({
            **product,

            "als_normalized": als_normalized,

            "llm_normalized": llm_normalized,

            "hybrid_score": hybrid_score,

            "llm_weight": llm_weight,

            "effective_llm_weight": effective_weight,

            "fallback_used": fallback_used
        })

    ranking.sort(
        key=lambda item: (
            -item["hybrid_score"],
            item["als_rank"]
        )
    )

    for rank, item in enumerate(
        ranking,
        start=1
    ):

        item["hybrid_rank"] = rank

        item["rank_change"] = (
            item["als_rank"] - rank
        )

    if {
        item["parent_asin"]
        for item in ranking
    } != set(product_ids):

        raise RuntimeError(
            "Candidate integrity violation."
        )

    return ranking