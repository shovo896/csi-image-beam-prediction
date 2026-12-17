import unittest
import numpy as np
from beam_prediction.demo_inputs import demo_features, sample_image


class DemoInputTests(unittest.TestCase):
    def test_feature_shapes_and_bounds(self):
        raw, geometry, synthetic = demo_features(.75, .4)
        self.assertEqual(len(geometry), 15)
        self.assertEqual(len(synthetic), 11)
        self.assertAlmostEqual(raw["r"], .85)
        self.assertTrue(np.isfinite(geometry).all())
        self.assertTrue(synthetic.between(0, 1).all())

    def test_previous_sample_is_displacement(self):
        raw, _, _ = demo_features(.75, .4, (.55, .25))
        self.assertAlmostEqual(raw["displacement"], .25)

    def test_image(self):
        self.assertEqual(sample_image().size, (256, 256))
        self.assertEqual(sample_image().mode, "RGB")


if __name__ == "__main__":
    unittest.main()
