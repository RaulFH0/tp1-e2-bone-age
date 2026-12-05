"""Avalia os baselines salvos na validação oficial do TP2."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from joblib import load
import numpy as np

from tp2.run_baselines import PREDICTION_FIELDS, SEED, extract_features


VALIDATION_SIZE = 1_425
VALIDATION_MANIFEST = Path("data/raw/tp2/manifests/validation_official.csv")
VALIDATION_ARCHIVE = "Bone+Age+Validation+Set.zip"
VALIDATION_PARTS = ("boneage-validation-dataset-1", "boneage-validation-dataset-2")
VALIDATION_LABELS = "Validation Dataset.csv"
ARTIFACT = Path("results/tp2/baselines_train.joblib")
OUTPUT = Path("results/tp2/baselines_validation.csv")


def read_validation_rows(manifest_path, labels_path):
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["image_id", "image_path", "bone_age"]:
            raise ValueError("O manifesto deve conter image_id,image_path,bone_age.")
        rows = list(reader)
    ids = {row["image_id"] for row in rows}
    if len(rows) != VALIDATION_SIZE or len(ids) != VALIDATION_SIZE:
        raise ValueError(f"O manifesto deve ter {VALIDATION_SIZE} IDs distintos.")

    labels = {}
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"Image ID", "male", "Bone Age (months)"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{labels_path.name} deve conter Image ID, male e Bone Age (months).")
        for row in reader:
            image_id = row["Image ID"]
            if image_id in labels:
                raise ValueError(f"ID duplicado nos rotulos: {image_id!r}.")
            male = (row["male"] or "").casefold()
            if male not in ("true", "false"):
                raise ValueError(f"Valor de male invalido para o ID {image_id!r}.")
            labels[image_id] = (int(row["Bone Age (months)"]), float(male == "true"))

    if ids != labels.keys():
        raise ValueError("Os IDs do manifesto e dos rotulos oficiais devem coincidir.")
    for row in rows:
        image_id = row["image_id"]
        if not image_id or not image_id.isascii() or not image_id.isdecimal():
            raise ValueError(f"ID invalido no manifesto: {image_id!r}.")
        path = row["image_path"] or ""
        part = path.partition("/")[0]
        if part not in VALIDATION_PARTS or path != f"{part}/{image_id}.png":
            raise ValueError(f"Caminho de validacao invalido para o ID {image_id}.")
        age, male = labels[image_id]
        if age < 0 or int(row["bone_age"]) != age:
            raise ValueError(f"Idade invalida ou divergente para o ID {image_id}.")
        row.update(bone_age=age, male=male)
    return rows


def predict_hog(archive_path, rows, scaler, model):
    predictions = np.empty(len(rows), dtype=float)
    with ZipFile(archive_path) as archive:
        for part in VALIDATION_PARTS:
            indices = [i for i, row in enumerate(rows) if row["image_path"].startswith(f"{part}/")]
            part_rows = [rows[i] for i in indices]
            expected_paths = Counter(row["image_path"] for row in part_rows)
            member_name = f"Bone Age Validation Set/{part}.zip"
            # O arquivo temporário permite acesso aleatório sem reler o ZIP externo a cada PNG.
            with archive.open(member_name) as member, TemporaryFile() as inner:
                copyfileobj(member, inner)
                inner.seek(0)
                with ZipFile(inner) as images:
                    png_paths = Counter(
                        entry.filename for entry in images.infolist()
                        if not entry.is_dir() and entry.filename.lower().endswith(".png")
                    )
                    if png_paths != expected_paths:
                        missing = sum((expected_paths - png_paths).values())
                        extra = sum((png_paths - expected_paths).values())
                        raise ValueError(
                            f"PNGs de {part}.zip divergem do manifesto "
                            f"({missing} ausentes, {extra} extras ou duplicados)."
                        )
                    if part_rows:
                        features = extract_features(images, part_rows)
                        values = np.asarray(model.predict(scaler.transform(features)), dtype=float)
                        if values.shape != (len(part_rows),):
                            raise ValueError(f"O modelo deve prever uma idade por ID em {part}.")
                        predictions[indices] = values
    return predictions


def evaluate(bases_dir, manifest_path, artifact_path, destination):
    rows = read_validation_rows(manifest_path, bases_dir / VALIDATION_LABELS)
    artifact = load(artifact_path)
    predictions = {
        "media_treino_tp1": np.full(len(rows), float(artifact["mean_age_months"])),
        "hog_gb_tp1": predict_hog(
            bases_dir / VALIDATION_ARCHIVE, rows, artifact["scaler"], artifact["model"]
        ),
    }
    targets = np.asarray([row["bone_age"] for row in rows], dtype=float)
    mae = {}
    for config_id, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Previsoes nao finitas para {config_id}.")
        mae[config_id] = float(np.abs(values - targets).mean())

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(PREDICTION_FIELDS)
            for config_id, values in predictions.items():
                writer.writerows(
                    (row["image_id"], config_id, SEED, value)
                    for row, value in zip(rows, values, strict=True)
                )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    for config_id, value in mae.items():
        print(f"{config_id}: MAE = {value:.4f} meses | cobertura = {len(rows)}/{VALIDATION_SIZE} IDs")
    print(f"{len(rows) * len(predictions)} previsoes: {destination.resolve()}")
    return mae


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases-dir", type=Path, required=True, help="Pasta do ZIP e CSV oficiais.")
    parser.add_argument("--validation-manifest", type=Path, default=VALIDATION_MANIFEST)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        evaluate(args.bases_dir, args.validation_manifest, args.artifact, args.output)
    except (OSError, BadZipFile, csv.Error, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Falha na avaliacao dos baselines: {exc}\n")


if __name__ == "__main__":
    main()
