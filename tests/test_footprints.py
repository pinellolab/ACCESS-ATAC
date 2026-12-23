"""Offline checks for the final motif-independent footprint analysis."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PIPELINE = Path(__file__).resolve().parents[1] / "02_tfbs_prediction"
sys.path.insert(0, str(PIPELINE))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PIPELINE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scoring = load_script("08_score_center_only")
evaluation = load_script("09_evaluate_footprint_auroc")


def direct_score(x, center):
    """Independent definition for one nucleotide, including both even and odd core widths."""
    best = 0.0
    for width in range(20, 51):
        a = center - width // 2
        b = a + width
        depletion = np.maximum(-x[a:b], 0).mean()
        for f in range(10, 31):
            flank = np.r_[x[a - f : a], x[b : b + f]]
            best = max(best, depletion + np.maximum(flank, 0).mean())
    return best


class Footprints(unittest.TestCase):
    def test_center_assignment_and_regional_scores(self):
        x = np.random.default_rng(42).normal(size=700).astype(np.float32)
        starts = np.array([100, 170, 496])
        ends = np.array([101, 179, 508])
        values, offsets, q95 = scoring.score_block(x, starts, ends)
        for j, (a, b) in enumerate(zip(starts, ends)):
            actual = values[offsets[j] : offsets[j + 1]]
            expected = [direct_score(x, i) for i in range(a, b)]
            np.testing.assert_allclose(actual, expected, rtol=1e-6)
            self.assertAlmostEqual(q95[j], np.quantile(actual.astype(float), 0.95), places=12)

    def test_regions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "peaks.narrowPeak"
            path.write_text("chr1\t220\t245\nchr1\t200\t220\nchr1\t203\t210\nchr1\t250\t300\n")
            self.assertEqual(
                scoring.merged_regions(path, {"chr1": 500}), [("chr1", 200, 245), ("chr1", 250, 300)]
            )
            with self.assertRaises(ValueError):
                scoring.merged_regions(path, {"chr1": 305})

    def test_half_open_labels(self):
        # End-only overlap, a summit at a left boundary, an invalid offset,
        # no overlap, and a nested peak with a summit inside a broader peak.
        labels = evaluation.labels_for_regions(
            np.array([10, 20, 40, 60, 80]),
            np.array([20, 30, 50, 70, 90]),
            np.array([15, 42, 70, 81]),
            np.array([25, 45, 99, 84]),
            np.array([5, -1, 0, 1]),
        )
        np.testing.assert_array_equal(labels, [-1, 1, -1, 0, 1])

    def test_published_examples(self):
        files = evaluation.study_panel()
        self.assertEqual(len(files), 774)
        self.assertEqual(evaluation.EXAMPLES["K562"]["peak_id"], "ENCFF798LLI")
        self.assertEqual(evaluation.EXAMPLES["HepG2"]["peak_id"], "ENCFF254ZDA")


if __name__ == "__main__":
    unittest.main()
