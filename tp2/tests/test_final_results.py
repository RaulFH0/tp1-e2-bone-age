from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final"
SEEDS = {42, 123, 2026}


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        RESULTS / "predictions_final.csv",
        dtype={"image_id": str},
    )


@pytest.fixture(scope="module")
def metrics():
    return pd.read_csv(RESULTS / "metrics_by_seed.csv")


@pytest.fixture(scope="module")
def ranking():
    return pd.read_csv(RESULTS / "ranking.csv")


def test_final_prediction_schema(predictions):
    assert list(predictions.columns) == [
        "image_id",
        "config_id",
        "seed",
        "predicted_age_months",
    ]


def test_final_prediction_counts(predictions):
    assert len(predictions) == 42750
    assert predictions["image_id"].nunique() == 1425
    assert predictions["config_id"].nunique() == 10
    assert set(predictions["seed"]) == SEEDS


def test_final_prediction_integrity(predictions):
    assert not predictions.isna().any().any()

    assert not predictions.duplicated(
        ["image_id", "config_id", "seed"]
    ).any()

    assert np.isfinite(
        predictions["predicted_age_months"]
    ).all()


def test_final_coverage(predictions):
    reference_ids = set(predictions["image_id"])

    groups = predictions.groupby(["config_id", "seed"])

    assert len(groups) == 30

    for _, group in groups:
        assert len(group) == 1425
        assert set(group["image_id"]) == reference_ids


def test_final_seeds_per_configuration(predictions):
    for _, group in predictions.groupby("config_id"):
        assert set(group["seed"]) == SEEDS


def test_final_metrics(metrics, predictions):
    assert len(metrics) == 30

    assert not metrics.duplicated(
        ["config_id", "seed"]
    ).any()

    expected = set(
        predictions[["config_id", "seed"]]
        .itertuples(index=False, name=None)
    )

    actual = set(
        metrics[["config_id", "seed"]]
        .itertuples(index=False, name=None)
    )

    assert actual == expected

    assert np.isfinite(
        metrics[["mae_months", "rmse_months", "bias_months"]]
    ).all().all()

    assert metrics["mae_months"].ge(0).all()

    assert (
        metrics["rmse_months"] + 1e-8
        >= metrics["mae_months"]
    ).all()


def test_final_ranking_consistency(metrics, ranking):
    expected = (
        metrics.groupby("config_id")["mae_months"]
        .agg(["mean", "std", "count"])
        .sort_index()
    )

    actual = ranking.set_index("config_id").sort_index()

    assert len(actual) == 10
    assert actual["count"].eq(3).all()

    pd.testing.assert_frame_equal(
        expected,
        actual[["mean", "std", "count"]],
        check_dtype=False,
        rtol=1e-8,
        atol=1e-8,
    )


def test_final_checkpoint_ranking_order(ranking):
    assert ranking["mean"].is_monotonic_increasing
