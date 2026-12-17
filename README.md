# CSI-Image | Multimodal UAV Beam Prediction

A code-only research demonstration of staged, camera- and position-assisted beam selection for mmWave UAV communications. The pipeline predicts a **32-class beam index** from RGB imagery and geometry-derived features.

This repository reorganizes the core approach in the CSI-image research notebook into readable, reusable Python modules. It deliberately excludes the original notebook, execution outputs, training logs, trained checkpoints, private paths, and dataset files.

## Model architecture

```mermaid
flowchart LR
    A["RGB image · 3 × 224 × 224"] --> B["EfficientNet-B3 · 1536"]
    C["Planar position-derived proxies · 11"] --> D["Synthetic MLP · 256"]
    B --> E["Concatenate · 1792"]
    D --> E
    E --> F["Fusion head · 512 → 256"]
    G["Planar geometry · 15"] --> H["Geometry MLP · 128 → 96"]
    F --> I["Concatenate · 352"]
    H --> I
    I --> J["Classifier · 768 → 384 → 32"]
    J --> K["Top-k beam indices"]
```

| Stage | Input | Design |
|---|---|---|
| 1 | Synthetic position proxies | MLP: 11 → 256 → 256 → 32 |
| 2 | Camera image | EfficientNet-B3 pooled features → 512 → 32 |
| 3 | Image + synthetic | Concatenate 1536 + 256 → 512 → 256 → 32 |
| 4 | Image + synthetic + geometry | Concatenate 256 + 96 → 768 → 384 → 32 |

Stages 3 and 4 freeze the preceding trained encoders. The 512-unit image-only classifier head is not the image embedding used in stage 3.

## Quick start

Requires Python 3.10+, PyTorch and a compatible torchvision build. Use the appropriate PyTorch installation for your CPU/GPU platform.

```bash
git clone https://github.com/shovo896/csi-image-beam-prediction.git
cd csi-image-beam-prediction
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
beam-demo --top-k 5
```

The demo uses two artificial RGB tensors, 11-dimensional synthetic features and 15-dimensional geometry features. It initializes **untrained** models without downloading backbone weights. It shows forward-pass shapes and example top-k indices, not experimental accuracy.

## Repository layout

```text
src/beam_prediction/
├── features.py   # Planar geometry, synthetic feature construction, train-only normalization
├── data.py       # Local CSV schema, beam labels, image transformations, PyTorch dataset
├── models.py     # Four staged neural architectures
├── train.py      # Configurable fixed-epoch staged training and held-out evaluation
├── metrics.py    # Top-k accuracy and two-group performance attribution
└── demo.py       # Dataset-free forward-pass example
tests/
├── test_features.py
└── test_models.py
pyproject.toml    # Package/dependencies and CLI entry points
```

## Train on your own data

The original dataset is not bundled. The pipeline was designed for real-world multimodal beam selection with DeepSense 6G Scenario 23-style inputs. For this demo, export **separate train and test CSVs** using the following schema:

| Column | Description |
|---|---|
| `sample_id` | Unique sortable integer sample identifier |
| `image_path` | Local RGB path, relative to that CSV or absolute |
| `x`, `y` | Horizontal position coordinates in a consistent coordinate system |
| `label` | Zero-based beam class 0–31 |
| `block_id` | Optional acquisition-block identifier |

Normalize the input coordinate units before export; this demo does not infer a geographic reference system. Build labels from a 64-beam power vector (if available) by retaining every alternate entry and finding the argmax, as implemented in `labels_from_received_power`. If labels are already in the 32-class codebook, provide their zero-based indices. No measured CSI is needed.

```bash
beam-train --train-csv data/train.csv --test-csv data/test.csv --pretrained
```

The default stage budgets are 100, 20, 20 and 32 epochs. For a quick training-system check, use `--epochs 1 1 1 1`. Training does not save execution logs or checkpoints. The code evaluates each stage after its fixed epoch budget; it does not select epochs on test accuracy.

### Feature and evaluation notes

- The radio-like inputs are **synthetic position-derived proxies**, not channel measurements. Their phase argument is a scaled range; only its sine/cosine terms are periodic.
- The 15 geometry features use planar coordinates, trigonometric features, quadratic terms, inter-sample displacement and heading. Displacement is not velocity; altitude is excluded. Differences are computed within a split and acquisition block. If no explicit block is supplied, each observation is assigned its own block.
- Normalization statistics are estimated from the training partition only.
- Random crop, small rotation, color jitter and erasing reproduce the notebook's training transform; they do not establish physical beam-label invariance. Use `--no-spatial-augmentation` to disable crop/rotation while retaining the other transformations for a controlled comparison.
- Top-1, Top-3 and Top-5 scores assess beam-selection accuracy. The optional two-group Shapley calculation decomposes clean or condition-specific performance scores, not causal or per-pixel effects.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Scope

This is a simplified, code-only demonstration, not a complete reproduction archive or released pretrained system. The original split manifest, experiment artifacts, training checkpoints, and reported numerical results are intentionally not distributed. To reproduce research results, use the original data and exact experimental protocol.

**Author:** Md Ahadul Haque Suvo
