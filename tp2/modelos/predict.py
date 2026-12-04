"""Exportacao padronizada de previsoes do TP2."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


COLUMNS = [
    "image_id",
    "config_id",
    "seed",
    "predicted_age_months",
]


@torch.no_grad()
def predict(
    model,
    loader,
    device,
    config_id,
    seed,
):

    model.eval()

    records = []

    for batch in loader:

        images = batch["image"].to(device)

        predictions = (
            model(images)
            .float()
            .cpu()
            .numpy()
        )

        for image_id, age in zip(
            batch["image_id"],
            predictions,
            strict=True,
        ):

            records.append({
                "image_id": str(image_id),
                "config_id": config_id,
                "seed": int(seed),
                "predicted_age_months": float(age),
            })

    df = pd.DataFrame(
        records,
        columns=COLUMNS,
    )

    if len(df) != len(loader.dataset):
        raise ValueError(
            "Quantidade incorreta de previsoes."
        )

    if df.empty:
        raise ValueError("Previsoes vazias.")

    if not np.isfinite(
        df["predicted_age_months"]
    ).all():

        raise ValueError(
            "Previsoes nao finitas."
        )

    if df.duplicated(
        subset=[
            "image_id",
            "config_id",
            "seed",
        ]
    ).any():

        raise ValueError(
            "Previsoes duplicadas."
        )

    if hasattr(loader.dataset, "df"):

        expected_ids = set(
            loader.dataset.df["image_id"].astype(str)
        )

        if set(df["image_id"]) != expected_ids:
            raise ValueError(
                "IDs previstos diferem do manifesto."
            )

    return df


def export_predictions(
    predictions,
    output_path,
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions[COLUMNS].to_csv(
        output_path,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    print(
        f"Exportadas {len(predictions)} "
        f"previsoes para {output_path}"
    )

    return output_path