"""Exercita a avaliação com PNGs e artefatos sintéticos."""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from joblib import dump
import numpy as np
from PIL import Image

from tp2 import evaluate_baselines


class SyntheticScaler:
    def transform(self, features):
        if features.shape != (1, 6085):
            raise AssertionError(f"Formato inesperado dos atributos: {features.shape}")
        has_gradients = bool(np.any(features[:, :-1]))
        if has_gradients != bool(features[0, -1]):
            raise AssertionError("HOG e male devem acompanhar o ID da imagem")
        return features * 20


class SyntheticModel:
    def predict(self, features):
        return 10 + features[:, -1]


class BaselineEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "validation_official.csv"
        self.labels = self.root / "Validation Dataset.csv"
        self.artifact = self.root / "baselines_train.joblib"
        self.destination = self.root / "predictions.csv"
        self.manifest.write_text(
            "image_id,image_path,bone_age\n"
            "20,boneage-validation-dataset-2/20.png,34\n"
            "10,boneage-validation-dataset-1/10.png,12\n", encoding="utf-8"
        )
        self.labels.write_text(
            "Image ID,male,Bone Age (months)\n10,FALSE,12\n20,TRUE,34\n", encoding="utf-8"
        )
        dump({"scaler": SyntheticScaler(), "model": SyntheticModel(),
              "mean_age_months": 16.0}, self.artifact)
        self.write_archive()

    def write_archive(self, second_id="20", duplicate=False):
        with ZipFile(self.root / "Bone+Age+Validation+Set.zip", "w") as outer:
            for number, image_id in enumerate(("10", second_id), start=1):
                directory = f"boneage-validation-dataset-{number}"
                pixels = np.zeros((64, 32), dtype=np.uint8)
                if number == 2:
                    pixels[:, 16:] = 255
                with io.BytesIO() as png, io.BytesIO() as inner:
                    Image.fromarray(pixels).save(png, format="PNG")
                    with ZipFile(inner, "w") as part:
                        part.writestr(f"{directory}/{image_id}.png", png.getvalue())
                        if number == 2 and duplicate:
                            part.writestr(f"{directory}/10.png", png.getvalue())
                    outer.writestr(f"Bone Age Validation Set/{directory}.zip", inner.getvalue())

    def evaluate(self):
        with patch.object(evaluate_baselines, "VALIDATION_SIZE", 2):
            return evaluate_baselines.evaluate(
                self.root, self.manifest, self.artifact, self.destination
            )

    def test_exports_both_baselines_and_calculates_mae_by_id(self):
        self.assertEqual(self.evaluate(), {"media_treino_tp1": 11.0, "hog_gb_tp1": 3.0})
        with self.destination.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(list(csv.reader(stream)), [
                ["image_id", "config_id", "seed", "predicted_age_months"],
                ["20", "media_treino_tp1", "42", "16.0"],
                ["10", "media_treino_tp1", "42", "16.0"],
                ["20", "hog_gb_tp1", "42", "30.0"],
                ["10", "hog_gb_tp1", "42", "10.0"],
            ])

    def test_rejects_mismatched_labels_with_equal_row_count(self):
        self.labels.write_text(
            "Image ID,male,Bone Age (months)\n10,FALSE,12\n30,TRUE,34\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "IDs.*manifesto.*rotulos"):
            self.evaluate()
        self.assertFalse(self.destination.exists())

    def test_rejects_mismatched_zip_ids_with_equal_image_count(self):
        self.write_archive(second_id="30")
        with self.assertRaisesRegex(ValueError, "PNG.*manifesto"):
            self.evaluate()
        self.assertFalse(self.destination.exists())

    def test_rejects_extra_png_with_id_already_in_another_part(self):
        self.write_archive(duplicate=True)
        with self.assertRaisesRegex(ValueError, "PNG.*manifesto"):
            self.evaluate()
        self.assertFalse(self.destination.exists())
