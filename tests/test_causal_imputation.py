import unittest

import numpy as np

from src.data_loader import handle_missing_values


class ImputationTest(unittest.TestCase):
    def test_future_observations_cannot_change_an_earlier_row(self):
        past = np.array([[np.nan, 0], [2, 0], [0, 0]], dtype=np.float32)
        full = np.vstack([past, [90, 8], [0, np.nan]])
        expected = [[0, 0], [2, 0], [2, 0], [90, 8], [90, 8]]
        np.testing.assert_array_equal(handle_missing_values(full), expected)
        np.testing.assert_array_equal(handle_missing_values(past), expected[:3])
