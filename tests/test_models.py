import importlib.util
import unittest

HAS_DL = all(importlib.util.find_spec(x) is not None for x in ("torch", "torchvision", "timm"))


@unittest.skipUnless(HAS_DL, "Install PyTorch, torchvision and timm for architecture tests")
class ArchitectureTests(unittest.TestCase):
    def test_forward_shapes_and_frozen_encoders(self):
        import torch
        from beam_prediction.models import ImageOnly, SyntheticOnly, ImageSyntheticFusion, GeometryFusion
        from beam_prediction.metrics import count_topk
        image = ImageOnly(pretrained=False).eval()
        synth = SyntheticOnly().eval()
        fused = ImageSyntheticFusion(image, synth).eval()
        fused.freeze_encoders()
        full = GeometryFusion(fused).eval()
        full.freeze_encoders()
        full.train()
        self.assertFalse(full.image_synthetic.training)
        self.assertTrue(full.geometry_encoder.training)
        self.assertEqual(image.image_encoder.num_features, 1536)
        self.assertEqual(fused.classifier[2].in_features, 1792)
        self.assertEqual(full.classifier[2].in_features, 352)
        rgb = torch.randn(2, 3, 224, 224)
        proxy, geo = torch.rand(2, 11), torch.randn(2, 15)
        full.eval()
        with torch.no_grad():
            self.assertEqual(tuple(synth(proxy).shape), (2, 32))
            self.assertEqual(tuple(image(rgb).shape), (2, 32))
            self.assertEqual(tuple(fused(rgb, proxy).shape), (2, 32))
            self.assertEqual(tuple(full(rgb, geo, proxy).shape), (2, 32))
        self.assertEqual(count_topk(torch.eye(4), torch.arange(4), 1), 4)


if __name__ == "__main__":
    unittest.main()
