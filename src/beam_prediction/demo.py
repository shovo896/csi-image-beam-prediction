"""Offline architecture smoke demo; random inputs and untrained parameters."""
import argparse

import torch

from .models import ImageOnly, SyntheticOnly, ImageSyntheticFusion, GeometryFusion


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 33))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rgb = torch.randn(2, 3, 224, 224)
    geometry, proxy = torch.randn(2, 15), torch.rand(2, 11)
    image = ImageOnly(pretrained=False).eval()
    synthetic = SyntheticOnly().eval()
    fused = ImageSyntheticFusion(image, synthetic).eval()
    full = GeometryFusion(fused).eval()
    image_embedding = image.image_encoder(rgb)
    print("DEMO ONLY: random weights and artificial inputs; no research accuracy.")
    print("Image embedding:", tuple(image_embedding.shape))
    for name, logits in [
        ("Synthetic", synthetic(proxy)), ("Image", image(rgb)),
        ("Image + synthetic", fused(rgb, proxy)), ("Full fusion", full(rgb, geometry, proxy)),
    ]:
        print(f"{name}: logits {tuple(logits.shape)}; example top-{args.top_k} beams "
              f"{logits[0].topk(args.top_k).indices.tolist()}")


if __name__ == "__main__":
    main()
