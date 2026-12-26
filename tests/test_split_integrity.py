"""Synthetic data checks for chronological splits and train-only scaling."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import prepare_dataset


class SplitIntegrityTest(unittest.TestCase):
    def test_held_out_values_cannot_change_training_windows_or_scaler(self):
        data = np.column_stack((np.arange(1, 41, dtype=np.float32),
                                np.full(40, 7, dtype=np.float32)))
        changed = data.copy()
        changed[20:, 0] += 1000
        dates = pd.date_range("2026-01-01", periods=40, freq="5min")
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory, name) for name in ("original.csv", "changed.csv")]
            for path, values in zip(paths, (data, changed)):
                pd.DataFrame(values, index=dates, columns=["sensor1", "sensor2"]).to_csv(path)
            original, modified = [
                prepare_dataset(path, seq_len=3, pred_len=2, train_ratio=0.5, val_ratio=0.25)
                for path in paths
            ]

        np.testing.assert_allclose(original["mean"], data[:20].mean(axis=0))
        np.testing.assert_allclose(original["std"], [data[:20, 0].std(), 1])
        np.testing.assert_array_equal(original["mean"], modified["mean"])
        np.testing.assert_array_equal(original["std"], modified["std"])
        for before, after in zip(original["splits"]["train"], modified["splits"]["train"]):
            np.testing.assert_array_equal(before, after)

        for split, (start, end) in {"train": (0, 20), "val": (20, 30), "test": (30, 40)}.items():
            x, y = original["splits"][split]
            expected = (data[start:end] - original["mean"]) / original["std"]
            self.assertEqual(len(x), end - start - 3 - 2 + 1)
            np.testing.assert_allclose(x[0], expected[:3])
            np.testing.assert_allclose(y[0], expected[3:5])
            np.testing.assert_allclose(y[-1], expected[-2:])
