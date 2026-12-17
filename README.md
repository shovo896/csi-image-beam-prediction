# CSI-Image

**Multimodal UAV beam prediction with camera imagery and position-derived synthetic features**

A modular PyTorch research implementation of staged fusion for 32-class mmWave beam selection. The project combines an EfficientNet-B3 visual encoder, a position-derived synthetic-feature encoder and an explicit planar geometry branch.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-Model%20implementation-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Task-32--class%20beam%20selection-167A91?style=flat-square" alt="32-class beam selection">
  <img src="https://img.shields.io/badge/Scope-Code--only%20demo-59677A?style=flat-square" alt="Code-only demo">
</p>

**[Launch live demo ↗](https://shovo896.github.io/csi-image-beam-prediction/)** · [Demo](#demo) · [Architecture](#architecture) · [Installation](#installation) · [Training](#training) · [Repository](#repository-layout)

## Demo

### Browser feature explorer

Fly a UAV through an interactive, procedurally rendered urban environment. The synchronized external beam-alignment view and simulated ground-station RGB tracking camera make the sensing-to-beam mechanism visible in real time. Use the directional controls, keyboard, coordinates, or autonomous illustrative orbit; switch to a top-down view, inspect the schematic codebook and live telemetry, and explore the 11-dimensional synthetic and 15-dimensional geometric features. Local camera images can also be previewed privately.

**[Open Beam Prediction Lab ↗](https://shovo896.github.io/csi-image-beam-prediction/)** · [View demo source](docs/index.html) · [JavaScript feature implementation](docs/demo.js)

The virtual environment, camera frame, and flight altitude are illustrative; altitude is not a model input. The highlighted beam is selected geometrically for demonstration; it is not a trained-model prediction or a measured antenna pattern.

To launch it without Python or a dataset, open `docs/index.html` in a browser after cloning the repository. All computation and image preview occur locally; the explorer uses a schematic uniform 32-direction codebook and does **not** run neural inference.

### Interactive model demo

Run the Streamlit application to pass an image and planar coordinates through the implemented neural networks. Choose any of the four model variants and inspect the 32-class logits and top-k scores.

```bash
pip install -e ".[app]"
streamlit run examples/streamlit_app.py
```

> **Demo scope:** The interactive app initializes untrained model weights and uses artificial feature-calibration statistics. Its outputs demonstrate tensor flow and interface behavior, **not measured research accuracy or operational beam recommendations**. No original research data, results, logs or checkpoints are published.

For a dataset-free command-line model smoke test:

```bash
beam-demo --top-k 5
```

## Architecture

The system learns modality-specific representations before combining them through progressively trained fusion heads.

```mermaid
flowchart TD
    A["RGB image: 3 × 224 × 224"] --> B["EfficientNet-B3 · 1536"]
    C["Position-derived synthetic proxy · 11"] --> D["MLP · 256"]
    B --> E["Image-synthetic concatenation · 1792"]
    D --> E
    E --> F["Fusion head · 512 → 256"]
    G["Planar geometry · 15"] --> H["Geometry encoder · 128 → 96"]
    F --> I["Geometry-guided concatenation · 352"]
    H --> I
    I --> J["Classifier · 768 → 384 → 32"]
    J --> K["Top-k beam indices"]
```

| Stage | Input | Network dimensions |
|:--|:--|:--|
| Synthetic only | 11 synthetic position proxies | 11 → 256 → 256 → 32 |
| Image only | RGB image | EfficientNet-B3 (1536) → 512 → 32 |
| Image + synthetic | Pooled visual + synthetic embeddings | 1792 → 512 → 256 → 32 |
| Full geometry fusion | Intermediate fusion + geometry | 352 → 768 → 384 → 32 |

During stages 3 and 4, the preceding trained encoders remain frozen. Stage 3 combines the 1536-dimensional pooled image feature with the 256-dimensional synthetic feature; the image-only auxiliary classifier's 512-unit layer is not the visual embedding used for fusion.

## Installation

Requires Python 3.10+ with a compatible PyTorch and torchvision installation. CPU inference is supported; GPU acceleration is optional.

```bash
git clone https://github.com/shovo896/csi-image-beam-prediction.git
cd csi-image-beam-prediction
python -m venv .venv

# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e .
beam-demo --top-k 5
```

## Repository layout

```text
csi-image-beam-prediction/
├── src/beam_prediction/
│   ├── features.py        # Geometry, synthetic proxies and train-only scaling
│   ├── data.py            # Dataset, beam-label construction, image transforms
│   ├── models.py          # Four staged PyTorch model architectures
│   ├── train.py           # Fixed-epoch staged training and evaluation
│   ├── metrics.py         # Top-k metrics and group Shapley attribution
│   ├── demo_inputs.py     # Artificial calibration and RGB demo inputs
│   └── demo.py            # Dataset-free command-line forward pass
├── examples/
│   └── streamlit_app.py   # Interactive model forward-pass demo
├── docs/
│   ├── index.html         # UAV beam-alignment and feature explorer
│   ├── demo.js            # Interactive feature calculations
│   ├── beam_scene.js      # Procedural urban scene, camera view and beam selection
│   └── style.css
├── tests/                 # Features, demo inputs and architecture tests
└── pyproject.toml
```

## Training

The original research dataset is not distributed. The implementation targets DeepSense 6G Scenario 23-style multimodal inputs, but accepts your own local data as separate training and test CSVs.

| Column | Description |
|:--|:--|
| `sample_id` | Unique, sortable integer sample identifier |
| `image_path` | RGB image path, relative to the CSV or absolute |
| `x`, `y` | Horizontal coordinates in a consistent coordinate system |
| `label` | Zero-based beam index (0–31) |
| `block_id` | Optional acquisition-block identifier |

Use consistent coordinate units before export. For a 64-beam received-power vector, `labels_from_received_power` retains every alternate entry and finds the argmax of the resulting 32-entry vector.

```bash
beam-train --train-csv data/train.csv --test-csv data/test.csv --pretrained
```

The default epoch budgets are **100 / 20 / 20 / 32** for the four stages. For a short training-system check, set `--epochs 1 1 1 1`. Training does not write checkpoints or execution logs; each stage is assessed after its specified training budget, without test-based epoch selection.

## Experimental design notes

- Synthetic radio features are **position-derived proxies**, not measured channel-state information. The scaled-range phase argument is linear; its sine and cosine are periodic.
- Geometry consists of planar coordinates, trigonometric and quadratic terms, inter-sample displacement and heading. Neither altitude nor measured/time-normalized velocity is used. Displacement is calculated within each split and acquisition block.
- Feature scaling is fitted on the training partition only. Demo-specific statistics are fitted on a separate artificial reference grid.
- Image augmentation includes random crop, small rotation, color jitter and erasing. Label invariance is not assumed to be established. Use `--no-spatial-augmentation` for a controlled crop/rotation comparison.
- Top-1, Top-3 and Top-5 accuracy quantify ranking performance. Two-group Shapley attribution decomposes coalition scores rather than causal sensor effects or per-pixel importance.

## Tests

```bash
python -m unittest discover -s tests -v
```

The feature tests exercise construction, normalization, attribution and artificial demo inputs. The architecture test checks the embedding dimensions, frozen encoder behavior and four model outputs when PyTorch, torchvision and timm are installed.
