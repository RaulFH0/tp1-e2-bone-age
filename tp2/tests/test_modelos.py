"""Testes de integridade do protocolo experimental TP2."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


TP2_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = TP2_DIR / "results" / "development"

SEEDS = {42, 123, 2026}

PREDICTION_COLUMNS = [
    "image_id",
    "config_id",
    "seed",
    "predicted_age_months",
]


def test_internal_split():

    split = pd.read_csv(
        TP2_DIR / "splits/internal_seed42.csv",
        dtype={"image_id": str},
    )

    assert len(split) == 12611
    assert split["image_id"].is_unique
    assert not split["image_id"].isna().any()

    counts = split["split"].value_counts().to_dict()

    assert counts == {
        "train_internal": 11350,
        "dev_internal": 1261,
    }


def test_experimental_configuration():

    with open(
        TP2_DIR / "configs/modelos.yaml",
        encoding="utf-8-sig",
    ) as file:

        config = yaml.safe_load(file)

    assert set(config["reproducibility"]["seeds"]) == SEEDS
    assert config["training"]["epochs"] == 5
    assert config["training"]["batch_size"] == 16

    assert len(config["experiments"]) == 10

    experiments = {
        (item["architecture"], item["strategy"])
        for item in config["experiments"]
    }

    assert len(experiments) == 10

    assert config["phases"]["development"][
        "access_final_validation"
    ] is False

    assert config["phases"]["refit"]["checkpoint_selection"] == (
        "last_epoch"
    )


def test_development_predictions():

    predictions = pd.read_csv(
        RESULTS_DIR / "predictions_dev_complete.csv",
        dtype={"image_id": str},
    )

    split = pd.read_csv(
        TP2_DIR / "splits/internal_seed42.csv",
        dtype={"image_id": str},
    )

    expected_ids = set(
        split.loc[
            split["split"] == "dev_internal",
            "image_id",
        ]
    )

    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert len(predictions) == 37830

    assert not predictions.duplicated(
        ["image_id", "config_id", "seed"]
    ).any()

    assert np.isfinite(
        predictions["predicted_age_months"]
    ).all()

    assert predictions["config_id"].nunique() == 10
    assert set(predictions["seed"]) == SEEDS

    for (_, _), group in predictions.groupby(
        ["config_id", "seed"]
    ):

        assert len(group) == 1261
        assert set(group["image_id"]) == expected_ids


def test_development_ranking():

    metrics = pd.read_csv(
        RESULTS_DIR / "metrics_dev_complete.csv"
    )

    ranking = pd.read_csv(
        RESULTS_DIR / "ranking_dev_complete.csv"
    )

    assert len(metrics) == 30
    assert len(ranking) == 10

    assert ranking["seeds"].eq(3).all()

    assert not metrics.duplicated(
        ["config_id", "seed"]
    ).any()

    calculated = (
        metrics.groupby("config_id")["mae_months"]
        .agg(["mean", "std"])
        .reset_index()
    )

    compared = ranking.merge(
        calculated,
        on="config_id",
        validate="one_to_one",
    )

    assert len(compared) == 10

    assert np.allclose(
        compared["mae_mean"],
        compared["mean"],
    )

    assert np.allclose(
        compared["mae_std"],
        compared["std"],
    )

    assert ranking.iloc[0]["config_id"] == (
        "vit_b_16_ft_scheduler_224_aug_main"
    )


def test_ablation_results():

    ranking = pd.read_csv(
        RESULTS_DIR / "ranking_ablation.csv"
    )

    assert len(ranking) == 3

    assert set(ranking["strategy"]) == {
        "ft_constant",
        "ft_scheduler",
        "ft_gradual",
    }

    assert ranking["seeds"].eq(3).all()

    assert ranking.iloc[0]["strategy"] == "ft_scheduler"
