"""Four staged predictors adapted from the CSI-image notebook."""
import torch
from torch import nn
import timm

GEOMETRY_DIM, PROXY_DIM, NUM_CLASSES = 15, 11, 32


class SyntheticOnly(nn.Module):
    def __init__(self, input_dim=PROXY_DIM, classes=NUM_CLASSES, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, classes),
        )

    def forward(self, proxy):
        return self.net(proxy)


class ImageOnly(nn.Module):
    def __init__(self, classes=NUM_CLASSES, dropout=0.30, pretrained=False):
        super().__init__()
        self.image_encoder = timm.create_model(
            "tf_efficientnet_b3_ns", pretrained=pretrained, num_classes=0)
        dim = self.image_encoder.num_features  # 1536 for EfficientNet-B3
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, 512),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(512, classes),
        )

    def forward(self, image):
        return self.classifier(self.image_encoder(image))

    def freeze_stem(self):
        for name, param in self.image_encoder.named_parameters():
            if name.startswith(("conv_stem", "bn1", "blocks.0")):
                param.requires_grad_(False)


class ImageSyntheticFusion(nn.Module):
    def __init__(self, image_model, synthetic_model, classes=NUM_CLASSES, dropout=0.30):
        super().__init__()
        self.image_encoder = image_model.image_encoder
        self.synthetic_encoder = nn.Sequential(*list(synthetic_model.net.children())[:-1])
        dim = self.image_encoder.num_features + 256  # 1792, not 768
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, 512),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(512, 256),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(256, classes),
        )

    def freeze_encoders(self):
        for encoder in (self.image_encoder, self.synthetic_encoder):
            encoder.requires_grad_(False)
            encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        # Frozen BatchNorm/dropout must not update even with a training head.
        for encoder in (self.image_encoder, self.synthetic_encoder):
            if not any(p.requires_grad for p in encoder.parameters()):
                encoder.eval()
        return self

    def embedding(self, image, proxy):
        fused = torch.cat((self.image_encoder(image), self.synthetic_encoder(proxy)), dim=1)
        return self.classifier[:-1](fused)

    def forward(self, image, proxy):
        return self.classifier[-1](self.embedding(image, proxy))


class GeometryFusion(nn.Module):
    def __init__(self, image_synthetic_model, geometry_dim=GEOMETRY_DIM, classes=NUM_CLASSES,
                 dropout=0.25):
        super().__init__()
        self.image_synthetic = image_synthetic_model
        self.geometry_encoder = nn.Sequential(
            nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, 128), nn.GELU(),
            nn.Dropout(0.10), nn.Linear(128, 96), nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(352), nn.Dropout(dropout), nn.Linear(352, 768), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(768, 384), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(384, classes),
        )

    def freeze_encoders(self):
        self.image_synthetic.requires_grad_(False)
        self.image_synthetic.eval()

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.image_synthetic.parameters()):
            self.image_synthetic.eval()
        return self

    def forward(self, image, geometry, proxy):
        previous = self.image_synthetic.embedding(image, proxy)
        geometry = self.geometry_encoder(geometry)
        return self.classifier(torch.cat((previous, geometry), dim=1))
