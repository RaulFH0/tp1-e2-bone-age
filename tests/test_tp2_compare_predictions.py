"""Testa a CLI com rótulos e previsões sintéticos."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SIZE = 1425
FIELDS = ("image_id", "config_id", "seed", "predicted_age_months")


class ComparePredictionsTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.labels = self.write_csv(
            "labels.csv", ("Image ID", "male", "Bone Age (months)"),
            ((i, "TRUE", i % 120) for i in range(1, SIZE + 1)),
        )

    def write_csv(self, name, fields, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    def predictions(self, config="baseline", seed=42, error=10):
        return [(i, config, seed, i % 120 + error) for i in range(SIZE, 0, -1)]

    def compare(self, *paths):
        return subprocess.run(
            [sys.executable, "-m", "tp2.compare_predictions", "--labels", str(self.labels),
             *map(str, paths)], cwd=ROOT, capture_output=True, text=True,
        )

    def test_pairs_by_id_and_keeps_seeds_separate_across_csvs(self):
        baseline = self.predictions()
        variable = [(i, "model", 42, i % 120 + (2 if i % 2 else 12))
                    for i in range(1, SIZE + 1)]
        first = self.write_csv("first.csv", FIELDS, baseline[:800] + variable)
        second = self.write_csv("second.csv", FIELDS, baseline[800:] + self.predictions("model", 43, 5))
        result = self.compare(first, second)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("baseline [seed=42] | 1425/1425 | 10.0000", result.stdout)
        self.assertIn("model [seed=42] | 1425/1425 | 6.9965", result.stdout)
        self.assertIn("model [seed=43] | 1425/1425 | 5.0000", result.stdout)
        self.assertIn("baseline [seed=42] vs model [seed=42] | n=1425 | 3.0035 | 712/713/0", result.stdout)
        self.assertIn("baseline [seed=42] vs model [seed=43] | n=1425 | 5.0000 | 0/1425/0", result.stdout)
        self.assertEqual(result.stdout.count(" | n="), 2)

    def test_rejects_duplicate_id_across_files(self):
        first = self.write_csv("first.csv", FIELDS, self.predictions())
        second = self.write_csv("second.csv", FIELDS, [(1, "baseline", 42, 11)])
        result = self.compare(first, second)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ID duplicado", result.stderr)
        self.assertIn("second.csv", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rejects_missing_and_extra_ids_even_with_correct_row_count(self):
        path = self.write_csv("predictions.csv", FIELDS,
                              self.predictions()[:-1] + [(1426, "baseline", 42, 20)])
        result = self.compare(path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ausentes=1 [1]", result.stderr)
        self.assertIn("extras=1 [1426]", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_checks_coverage_for_each_seed(self):
        path = self.write_csv("predictions.csv", FIELDS,
                              self.predictions() + self.predictions(seed=43)[:-1])
        result = self.compare(path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("baseline [seed=43]", result.stderr)
        self.assertIn("ausentes=1 [1]", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rejects_non_finite_predictions(self):
        path = self.write_csv("predictions.csv", FIELDS,
                              self.predictions()[:-1] + [(1, "baseline", 42, "NaN")])
        result = self.compare(path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Idade prevista nao finita", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rejects_a_csv_without_predictions_even_with_blank_lines(self):
        path = self.root / "empty.csv"
        path.write_text(",".join(FIELDS) + "\n\n", encoding="utf-8")
        result = self.compare(path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("arquivo sem previsoes", result.stderr)
