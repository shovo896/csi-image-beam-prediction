"""Example fixed-epoch staged training on local, pre-separated CSV files."""
import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import BeamDataset, image_transform, prepare_partitions
from .features import RADIO_COLUMNS
from .metrics import count_topk
from .models import ImageOnly, SyntheticOnly, ImageSyntheticFusion, GeometryFusion


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, forward, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0
    loss_sum = 0.0
    correct = {k: 0 for k in (1, 3, 5)}
    with torch.set_grad_enabled(training):
        for batch in loader:
            *inputs, labels = (t.to(device) for t in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = forward(model, inputs)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            n = labels.shape[0]
            total += n
            loss_sum += float(loss.detach()) * n
            for k in correct:
                correct[k] += count_topk(logits.detach(), labels, k)
    if total == 0:
        raise ValueError("Empty data loader")
    return {"loss": loss_sum / total, **{f"top{k}": 100*v/total for k, v in correct.items()}}


def fit_stage(name, model, train_loader, test_loader, device, forward, epochs, optimizer,
              smoothing=0.0, cosine=True):
    loss_fn = nn.CrossEntropyLoss(label_smoothing=smoothing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine else None
    for _ in range(epochs):
        run_epoch(model, train_loader, device, forward, loss_fn, optimizer)
        if scheduler:
            scheduler.step()
    # Test partition used only once, after the prescribed training budget.
    metric = run_epoch(model, test_loader, device, forward, loss_fn)
    print(name, {key: round(value, 4) for key, value in metric.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, nargs=4, default=[100, 20, 20, 32],
                        metavar=("SYNTHETIC", "IMAGE", "FUSION", "GEOMETRY"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true",
                        help="Download ImageNet backbone weights; not required by demo")
    parser.add_argument("--no-spatial-augmentation", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 2 or any(e < 1 for e in args.epochs):
        parser.error("batch-size must be >=2 and all epochs must be positive")
    seed_everything(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, test, _ = prepare_partitions(args.train_csv, args.test_csv)
    if len(train) < args.batch_size or len(test) == 0:
        parser.error("Training requires at least one full batch and nonempty test data")
    def loader(frame, training, proxy_only=False):
        if proxy_only:
            dataset = TensorDataset(torch.tensor(frame[RADIO_COLUMNS].to_numpy(), dtype=torch.float32),
                                    torch.tensor(frame["label"].to_numpy(), dtype=torch.long))
        else:
            dataset = BeamDataset(frame, image_transform(training, not args.no_spatial_augmentation))
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=training,
                          drop_last=training and len(dataset) % args.batch_size == 1,
                          num_workers=0, pin_memory=dev.type == "cuda")

    tr, te = loader(train, True), loader(test, False)
    st, se = loader(train, True, True), loader(test, False, True)
    synth = SyntheticOnly().to(dev)
    fit_stage("Synthetic only", synth, st, se, dev, lambda m, x: m(x[0]),
              args.epochs[0], torch.optim.AdamW(synth.parameters(), lr=3e-4, weight_decay=1e-3))
    image = ImageOnly(pretrained=args.pretrained).to(dev)
    image.freeze_stem()
    image_groups = [{"params": [p for p in image.image_encoder.parameters() if p.requires_grad], "lr": 5e-5},
                    {"params": image.classifier.parameters(), "lr": 3e-4}]
    fit_stage("Image only", image, tr, te, dev, lambda m, x: m(x[0]), args.epochs[1],
              torch.optim.AdamW(image_groups, weight_decay=1e-4))
    fused = ImageSyntheticFusion(image, synth).to(dev)
    fused.freeze_encoders()
    fit_stage("Image + synthetic", fused, tr, te, dev, lambda m, x: m(x[0], x[2]),
              args.epochs[2], torch.optim.AdamW(fused.classifier.parameters(), lr=3e-4, weight_decay=1e-4))
    full = GeometryFusion(fused).to(dev)
    full.freeze_encoders()
    trainable = list(full.geometry_encoder.parameters()) + list(full.classifier.parameters())
    fit_stage("Full geometry fusion", full, tr, te, dev, lambda m, x: m(*x),
              args.epochs[3], torch.optim.AdamW(trainable, lr=4e-4, weight_decay=1e-4),
              smoothing=0.03)


if __name__ == "__main__":
    main()
