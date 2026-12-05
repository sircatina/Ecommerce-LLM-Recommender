import math

import pytest

from src.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate_at_k
)


RECOMMENDED = ["P1", "P2", "P3", "P4", "P5"]

RELEVANT = {"P2", "P4", "P8"}


def test_precision():

    assert precision_at_k(
        RECOMMENDED, RELEVANT, 5
    ) == pytest.approx(2 / 5)


def test_recall():

    assert recall_at_k(
        RECOMMENDED, RELEVANT, 5
    ) == pytest.approx(2 / 3)


def test_ndcg():

    dcg = (
        1 / math.log2(3)
        + 1 / math.log2(5)
    )

    idcg = (
        1 / math.log2(2)
        + 1 / math.log2(3)
        + 1 / math.log2(4)
    )

    assert ndcg_at_k(
        RECOMMENDED, RELEVANT, 5
    ) == pytest.approx(dcg / idcg)


def test_perfect_ranking():

    recommended = ["P2", "P4", "P8"]

    assert precision_at_k(
        recommended, RELEVANT, 3
    ) == 1.0

    assert recall_at_k(
        recommended, RELEVANT, 3
    ) == 1.0

    assert ndcg_at_k(
        recommended, RELEVANT, 3
    ) == pytest.approx(1.0)


def test_no_relevant_recommendations():

    recommended = ["P10", "P11", "P12"]

    assert precision_at_k(
        recommended, RELEVANT, 3
    ) == 0.0

    assert recall_at_k(
        recommended, RELEVANT, 3
    ) == 0.0

    assert ndcg_at_k(
        recommended, RELEVANT, 3
    ) == 0.0


def test_empty_ground_truth():

    assert recall_at_k(
        RECOMMENDED, set(), 5
    ) == 0.0

    assert ndcg_at_k(
        RECOMMENDED, set(), 5
    ) == 0.0


def test_hit_rate():

    assert hit_rate_at_k(
        RECOMMENDED, RELEVANT, 5
    ) == 1.0

    assert hit_rate_at_k(
        RECOMMENDED, RELEVANT, 1
    ) == 0.0


def test_duplicate_recommendations():

    with pytest.raises(ValueError):

        precision_at_k(
            ["P2", "P2"],
            RELEVANT,
            2
        )


def test_invalid_k():

    with pytest.raises(ValueError):

        precision_at_k(
            RECOMMENDED,
            RELEVANT,
            0
        )