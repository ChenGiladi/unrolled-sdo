from __future__ import annotations

import pytest

from scripts.controlled_benchmark_v3 import select_stable_threshold_from_rows


def _row(index: int, threshold: float, precision: float, recall: float, f1: float) -> dict:
    return {
        "candidate_index": index,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "selected": int(index == 2),
    }


def test_stable_rule_selects_lowest_precision_qualified_near_optimum() -> None:
    rows = [
        _row(0, 0.20, 0.70, 0.99, 0.82),
        _row(1, 0.30, 0.81, 0.94, 0.88),
        _row(2, 0.90, 0.95, 0.90, 0.89),
        _row(3, 1.40, 0.99, 0.83, 0.90),
    ]

    threshold, details = select_stable_threshold_from_rows(rows)

    assert threshold == pytest.approx(0.30)
    assert [row["selected"] for row in rows] == [0, 1, 0, 0]
    assert details["maximum_validation_f1"] == pytest.approx(0.90)
    assert details["selected_validation_f1"] == pytest.approx(0.88)
    assert details["precision_floor_fallback_used"] is False
    assert details["eligible_candidate_count"] == 3


def test_stable_rule_falls_back_to_lowest_near_optimum_without_precision_floor() -> None:
    rows = [
        _row(0, 0.10, 0.60, 0.98, 0.75),
        _row(1, 0.25, 0.72, 0.95, 0.82),
        _row(2, 0.80, 0.79, 0.91, 0.84),
    ]

    threshold, details = select_stable_threshold_from_rows(rows)

    assert threshold == pytest.approx(0.25)
    assert [row["selected"] for row in rows] == [0, 1, 0]
    assert details["precision_floor_fallback_used"] is True
    assert details["eligible_candidate_count"] == 2


@pytest.mark.parametrize(
    "rows, kwargs",
    [
        ([], {}),
        ([_row(0, 0.1, 0.8, 0.8, float("nan"))], {}),
        ([_row(0, 0.1, 0.8, 0.8, 0.8)], {"f1_slack": -0.1}),
        ([_row(0, 0.1, 0.8, 0.8, 0.8)], {"minimum_precision": 1.1}),
    ],
)
def test_stable_rule_fails_closed_on_invalid_inputs(rows: list[dict], kwargs: dict) -> None:
    with pytest.raises(ValueError):
        select_stable_threshold_from_rows(rows, **kwargs)
