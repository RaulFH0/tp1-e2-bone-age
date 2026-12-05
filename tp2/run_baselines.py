"""Fit the two TP1 baselines and export predictions on the official training set."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from joblib import dump
from skimage.feature import hog
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from src.image_preprocessing import preprocess_image


TRAIN_ARCHIVE = "Bone+Age+Training+Set.zip"
ANNOTATIONS_ARCHIVE = "Bone+Age+Training+Set+Annotations.zip"
TRAIN_MANIFEST = Path("data/raw/tp2/manifests/train_official.csv")
TRAIN_SIZE = 12_611
SMOKE_SIZE = 24
SEED = 42
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (16, 16),
    "cells_per_block": (2, 2),
    "feature_vector": True,
}
PREDICTION_FIELDS = ("image_id", "config_id", "seed", "predicted_age_months")


def read_training_rows(manifest_path, annotations_path):
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["image_id", "image_path", "bone_age"]:
            raise ValueError("O manifesto deve conter image_id,image_path,bone_age.")
        rows = list(reader)

    ids = {row["image_id"] for row in rows}
    if len(rows) != TRAIN_SIZE or len(ids) != TRAIN_SIZE:
        raise ValueError(f"O manifesto deve ter {TRAIN_SIZE} IDs de treino distintos.")

    annotations = {}
    with ZipFile(annotations_path) as archive, archive.open("train.csv") as member:
        with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not {"id", "boneage", "male"}.issubset(reader.fieldnames or ()):
                raise ValueError("train.csv deve conter id, boneage e male.")
            for row in reader:
                image_id = row["id"]
                if image_id in annotations:
                    raise ValueError(f"ID duplicado em train.csv: {image_id!r}")
                male = (row["male"] or "").casefold()
                if male not in ("true", "false"):
                    raise ValueError(f"Valor de male invalido em train.csv para o ID {image_id!r}.")
                annotations[image_id] = (int(row["boneage"]), float(male == "true"))

    if ids != annotations.keys():
        raise ValueError("Os IDs do manifesto e de train.csv devem coincidir.")
    for row in rows:
        image_id = row["image_id"]
        if not image_id or not image_id.isascii() or not image_id.isdecimal():
            raise ValueError(f"ID invalido no manifesto: {image_id!r}")
        if row["image_path"] != f"boneage-training-dataset/{image_id}.png":
            raise ValueError(f"Caminho de treino invalido no manifesto para o ID {image_id}.")
        official_age, male = annotations[image_id]
        if official_age < 0 or int(row["bone_age"]) != official_age:
            raise ValueError(f"Idade do manifesto diverge de train.csv para o ID {image_id}.")
        row["bone_age"] = official_age
        row["male"] = male
    return rows


def extract_features(archive, rows):
    def descriptor(row):
        with io.BytesIO(archive.read(row["image_path"])) as image:
            pixels = preprocess_image(image)
        return np.concatenate([hog(pixels, **HOG_PARAMS), [row["male"]]])

    first = descriptor(rows[0])
    features = np.empty((len(rows), first.size), dtype=first.dtype)
    features[0] = first
    for index, row in enumerate(rows[1:], start=1):
        features[index] = descriptor(row)
    return features


def run(bases_dir, manifest_path, output_dir, smoke):
    rows = read_training_rows(manifest_path, bases_dir / ANNOTATIONS_ARCHIVE)
    if smoke:
        rows = rows[:SMOKE_SIZE]
        filename = "baselines_smoke.csv"
        print(f"Teste de execucao: primeiros {len(rows)} IDs do manifesto de treino.")
    else:
        filename = "baselines_train.csv"
        print(f"Treino completo: {len(rows)} IDs.")

    targets = np.asarray([row["bone_age"] for row in rows], dtype=float)
    print(f"Extraindo HOG das {len(rows)} imagens do ZIP oficial...", flush=True)
    with ZipFile(bases_dir / TRAIN_ARCHIVE) as archive:
        features = extract_features(archive, rows)
    # A mesma transformação do TP1, reutilizando a matriz de treino em memória.
    scaler = StandardScaler(copy=False)
    features = scaler.fit_transform(features)
    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=SEED
    )
    print("Ajustando Gradient Boosting no treino...", flush=True)
    model.fit(features, targets)
    mean_age = float(targets.mean())
    output_dir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        artifact = output_dir / "baselines_train.joblib"
        dump({"model": model, "scaler": scaler, "mean_age_months": mean_age}, artifact)
        print(f"Artefato de treino: {artifact.resolve()}")

    predictions = {
        "media_treino_tp1": np.full(len(rows), mean_age),
        "hog_gb_tp1": model.predict(features),
    }

    destination = output_dir / filename
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(PREDICTION_FIELDS)
        for config_id, values in predictions.items():
            writer.writerows(
                (row["image_id"], config_id, SEED, value)
                for row, value in zip(rows, values, strict=True)
            )
    print(f"{len(rows) * len(predictions)} previsoes no proprio treino: {destination.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases-dir", type=Path, required=True, help="Pasta dos ZIPs oficiais.")
    parser.add_argument("--train-manifest", type=Path, default=TRAIN_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tp2"))
    parser.add_argument("--smoke", action="store_true", help="Executa com 24 IDs de treino.")
    args = parser.parse_args()
    try:
        run(args.bases_dir, args.train_manifest, args.output_dir, args.smoke)
    except (OSError, BadZipFile, csv.Error, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Falha na execucao dos baselines: {exc}\n")


if __name__ == "__main__":
    main()
