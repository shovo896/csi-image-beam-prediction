import unittest

import numpy as np
import pandas as pd

from beam_prediction.features import (
    build_features, FeatureScaler, GEOMETRY_COLUMNS, RADIO_COLUMNS,
)
from beam_prediction.metrics import group_shapley


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"sample_id": [4, 2, 3], "x": [3., 1., 2.],
                                   "y": [4., 0., 0.], "block_id": [0, 0, 0]})

    def test_shapes_and_geometry(self):
        feat = build_features(self.frame)
        self.assertEqual(len(GEOMETRY_COLUMNS), 15)
        self.assertEqual(len(RADIO_COLUMNS), 11)
        np.testing.assert_allclose(feat["r"], [1, 2, 5])
        np.testing.assert_allclose(feat["displacement"], [0, 1, np.sqrt(17)])
        np.testing.assert_allclose(feat["phase_shift_proxy"], [2*np.pi, 4*np.pi, 10*np.pi])

    def test_default_blocks(self):
        feat = build_features(self.frame.drop(columns="block_id"))
        np.testing.assert_allclose(feat["displacement"], 0)

    def test_train_only_scaling(self):
        train = build_features(self.frame)
        test = build_features(pd.DataFrame({"sample_id": [9], "x": [99.], "y": [3.]}))
        scaler = FeatureScaler.fit(train)
        transformed = scaler.transform(train)
        transformed_test = scaler.transform(test)
        np.testing.assert_allclose(transformed[GEOMETRY_COLUMNS].mean(), 0, atol=1e-8)
        self.assertTrue(transformed_test[RADIO_COLUMNS].ge(0).all().all())
        self.assertTrue(transformed_test[RADIO_COLUMNS].le(1).all().all())
        self.assertAlmostEqual(scaler.mean["x"], 2.0)

    def test_duplicate_sample_rejected(self):
        with self.assertRaises(ValueError):
            build_features(pd.concat([self.frame, self.frame]))

    def test_shapley_efficiency(self):
        a = group_shapley(70, 50, 80)
        self.assertAlmostEqual(a.baseline + a.image + a.synthetic, a.joint)


if __name__ == "__main__":
    unittest.main()
