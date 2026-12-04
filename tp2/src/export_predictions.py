"""Garante o CSV combinado do TP2: image_id,config_id,seed,predicted_age_months."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ("image_id", "config_id", "seed", "predicted_age_months")


def to_prediction_frame(
    image_ids,
    predicted_age_months,
    *,
    config_id: str,
    seed: int,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "image_id": list(image_ids),
            "config_id": config_id,
            "seed": int(seed),
            "predicted_age_months": [float(x) for x in predicted_age_months],
        }
    )
    return frame[list(COLUMNS)]


def save_predictions(frame: pd.DataFrame, path: Path) -> None:
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"faltam colunas {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[list(COLUMNS)].to_csv(path, index=False)
