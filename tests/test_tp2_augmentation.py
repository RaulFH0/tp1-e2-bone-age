"""Testes das políticas de aumento e da seleção de casos de XAI."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tp2.src.augmentation import AUG_MAIN, augment_image, config_id, maybe_mixup, rng_for
from tp2.src.export_predictions import to_prediction_frame
from tp2.src.select_xai_cases import filter_split, select_cases


class TestAugmentation(unittest.TestCase):
    def test_output_size_and_mode(self) -> None:
        src = Image.fromarray(np.full((224, 224), 40, dtype=np.uint8), mode="L")
        out = augment_image(src, "aug_main", seed=42, image_id="1", epoch=0)
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.mode, "L")

    def test_deterministic_per_id(self) -> None:
        always = replace(AUG_MAIN, p_geom=1.0, p_photo=1.0)
        src = Image.fromarray(np.arange(224 * 224, dtype=np.uint8).reshape(224, 224), mode="L")
        a = np.asarray(augment_image(src, always, seed=42, image_id="10", epoch=1))
        b = np.asarray(augment_image(src, always, seed=42, image_id="10", epoch=1))
        c = np.asarray(augment_image(src, always, seed=42, image_id="11", epoch=1))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_noaug_is_identity_photometry(self) -> None:
        src = Image.fromarray(np.full((32, 32), 80, dtype=np.uint8), mode="L")
        out = augment_image(src, "noaug", seed=0, image_id="x", epoch=0)
        np.testing.assert_array_equal(np.asarray(src), np.asarray(out))

    def test_mixup_label(self) -> None:
        rng = rng_for(0, "mix", 0)
        img_a = np.zeros((8, 8), dtype=np.float32)
        img_b = np.ones((8, 8), dtype=np.float32)
        from tp2.src.augmentation import AUG_ALT

        mixed, age = maybe_mixup(img_a, 100.0, img_b, 200.0, AUG_ALT, rng)
        self.assertTrue(0.0 <= age <= 200.0)
        self.assertEqual(mixed.shape, (8, 8))

    def test_config_id(self) -> None:
        self.assertEqual(config_id("resnet50_ft", "aug_main"), "resnet50_ft_aug_main")


class TestXaiSelection(unittest.TestCase):
    def test_groups_exist(self) -> None:
        rows = []
        for i in range(40):
            rows.append(
                {
                    "image_id": i,
                    "predicted_age_months": 120 + (i - 20) * 3,
                    "boneage": 120,
                    "male": i % 2 == 0,
                }
            )
        selected = select_cases(pd.DataFrame(rows), k=4)
        self.assertIn("acerto", set(selected["grupo"]))
        self.assertIn("erro", set(selected["grupo"]))
        self.assertIn("limiar", set(selected["grupo"]))
        self.assertGreaterEqual(selected["sexo"].nunique(), 2)

    def test_filter_split_dev_internal(self) -> None:
        preds = pd.DataFrame(
            {
                "image_id": [1, 2, 3, 4],
                "predicted_age_months": [10.0, 20.0, 30.0, 40.0],
            }
        )
        splits = pd.DataFrame(
            {
                "image_id": [1, 2, 3, 4],
                "split": ["train_internal", "dev_internal", "dev_internal", "train_internal"],
            }
        )
        path = Path("tp2/results/_tmp_split_test.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        splits.to_csv(path, index=False)
        try:
            filtered = filter_split(preds, path, "dev_internal")
            self.assertEqual(sorted(filtered["image_id"].tolist()), [2, 3])
        finally:
            path.unlink(missing_ok=True)


class TestExport(unittest.TestCase):
    def test_column_order(self) -> None:
        frame = to_prediction_frame([1, 2], [10.5, 11.0], config_id="resnet50_ft_noaug", seed=42)
        self.assertEqual(list(frame.columns), ["image_id", "config_id", "seed", "predicted_age_months"])


if __name__ == "__main__":
    unittest.main()
