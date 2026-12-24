# GeoLoq — Visual Geolocation with PyTorch & Grad-CAM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--101-ee4c2c.svg)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-Web%20App-orange.svg)](https://www.gradio.app/)
[![Hugging Face Spaces](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-yellow.svg)](https://huggingface.co/spaces/skiessq/GeoLoq)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

GeoLoq is a two-stage computer vision pipeline that predicts the **country** (19 classes) and, when located in Portugal, the **Portuguese city** (8 classes) from street-view imagery. It uses ImageNet-pretrained **ResNet-101** transfer learning, compares **ABC**, **PSO**, and **Grid Search** hyperparameter optimization, and explains every prediction with **Grad-CAM** heatmaps through an interactive **Gradio** web interface — try the **[live demo on Hugging Face Spaces](https://huggingface.co/spaces/skiessq/GeoLoq)**.

---

## Architecture

```mermaid
flowchart LR
    A["Input Street-View Image (224x224)"] --> B["ResNet-101 Country Classifier (layer4 fine-tuned)"]
    B --> C["Top-3 Country Predictions + Grad-CAM"]
    B --> D{"Predicted == PT?"}
    D -- Yes --> E["ResNet-101 PT City Classifier (layer4 fine-tuned)"]
    E --> F["Top-3 Portuguese Cities + Grad-CAM"]
    D -- No --> G["Return Country Result"]
```

- **Backbone:** Pretrained `ResNet-101` (`ResNet101_Weights.DEFAULT`) with `bn1`–`layer3` frozen (including running BatchNorm stats) and `layer4` fine-tuned.
- **Classification Head:** `Linear(2048, 512) -> BatchNorm1d -> ReLU -> Dropout -> Linear(512, num_classes)`.
- **Training Recipe:** `AdamW` (`weight_decay=1e-4`), `CrossEntropyLoss(label_smoothing=0.1)`, `CosineAnnealingLR`, mixed precision (`AMP`), horizontal flips, and color jitter.
- **Explainability:** Grad-CAM computed over `backbone.layer4[-1]`.

---

## Dataset

Curated from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) using `data/prepare_dataset.py` and undersampled with `data/balance_dataset.py` (raw images are not included in this repository):

| Task | Classes | Cap per Class | Total Used | Train (100%) | Validation | Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Country Classification** | 19 | 2,000 | 37,372* | 23,917 | 5,980 | 7,475 |
| **Portuguese Cities** | 8 | 300 | 2,025 | 1,296 | 324 | 405 |

*\*17 countries at 2,000 images each, `NO` at 1,372, and `PT` capped from 2,025 to 2,000 during country training.*

- **Countries (19):** `AR`, `AU`, `BR`, `CA`, `DE`, `ES`, `FR`, `GB`, `GR`, `IT`, `JP`, `MX`, `NL`, `NO`, `PL`, `PT`, `SE`, `US`, `ZA`
- **Portuguese Cities (8):** `Braga` (270), `Coimbra` (274), `Faro` (197), `Grandola` (277), `Lisbon` (270), `Porto` (194), `Setubal` (273), `Vila Real` (270)

Expected directory layout after running the data scripts:

```text
dataset/
├── AR/*.jpg
├── ...
└── PT/
    ├── Braga/*.jpg
    ├── Coimbra/*.jpg
    └── ...
```

---

## Results

### Transfer Learning Gain vs. Earlier Custom CNN Benchmark

Prior to transfer learning, two custom CNNs trained from scratch were evaluated as initial benchmarks on the same tasks:

| Task | Custom CNN Baseline (Macro F1) | Custom CNN + Swarm HPO (Macro F1) | Best ResNet-101 (Test Macro F1) | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **19 Countries** | 0.52 | 0.54 | **0.7127** | **+17.3 p.p.** |
| **8 Portuguese Cities** | 0.66 | 0.68 | **0.8436** | **+16.4 p.p.** |

*Note: Detailed per-run evaluation tables below cover the ResNet-101 experiments implemented in `scripts/`.*

### 19-Country Classification (ResNet-101)

| Experiment | Train Fraction | Best LR | Best Dropout | Val Macro F1 | Test Macro F1 | Accuracy | Mean Spec | Macro AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 25% (5,979) | 1e-3 | 0.3500 | 0.5944 | 0.5900 | 59.46% | 0.9775 | 0.9282 |
| Baseline | 50% (11,958) | 1e-3 | 0.3500 | 0.6558 | 0.6523 | 65.48% | 0.9808 | 0.9490 |
| Baseline | 100% (23,917) | 1e-3 | 0.3500 | 0.7079 | 0.7055 | 70.38% | 0.9835 | 0.9615 |
| Grid Search (24 evals × 6 ep) | 100% | 0.001000 | 0.2500 | 0.7122 | 0.7078 | 70.65% | 0.9837 | 0.9607 |
| **ABC (9 evals × 6 ep)** | **100%** | **0.001893** | **0.2614** | **0.7215** | **0.7127** | **71.21%** | **0.9840** | **0.9632** |

### 8-Portuguese-City Classification (ResNet-101)

| Experiment | Train Fraction | Best LR | Best Dropout | Val Macro F1 | Test Macro F1 | Accuracy | Mean Spec | Macro AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 25% (324) | 1e-3 | 0.3500 | 0.6325 | 0.6421 | 64.94% | 0.9499 | 0.9062 |
| Baseline | 50% (648) | 1e-3 | 0.3500 | 0.7053 | 0.7534 | 75.80% | 0.9654 | 0.9515 |
| Baseline | 100% (1,296) | 1e-3 | 0.3500 | 0.8347 | 0.8242 | 82.96% | 0.9757 | 0.9717 |
| ABC (8 evals × 6 ep) | 100% | 0.000785 | 0.3550 | 0.8433 | 0.8141 | 81.73% | 0.9739 | 0.9701 |
| **Grid Search (24 evals × 6 ep)** | **100%** | **0.003000** | **0.1000** | **0.8292** | **0.8436** | **84.69%** | **0.9781** | **0.9784** |

### Key Takeaways

- **Strong data efficiency:** With just 25% of training data, fine-tuned ResNet-101 already beats the full-data custom CNN baseline on countries (`0.5900` vs. `0.54`).
- **Search efficiency:** ABC used **62–67% fewer optimization epochs** than Grid Search (54 / 48 vs. 144) while achieving the top 19-country test score (`0.7127` macro F1).
- **Geographic errors are visually plausible:** Country confusion clusters around neighboring/similar regions (`DE`/`NL`/`PL`, `ES`/`IT`/`PT`, `CA`/`US`, `NO`/`SE`). On Portuguese cities, `Grandola` reaches `100%` test recall (`55/55`).

---

## Visual Analysis

### Confusion Matrices (Best Models)

| 19 Countries — ResNet-101 + ABC | 8 Portuguese Cities — ResNet-101 + Grid Search |
| :---: | :---: |
| ![Country Confusion Matrix](assets/confusion_matrix_countries_abc.png) | ![City Confusion Matrix](assets/confusion_matrix_cities_grid.png) |

### Grad-CAM Interpretability Samples

| Country Prediction Heatmap | Portuguese City Prediction Heatmap |
| :---: | :---: |
| ![Country Grad-CAM](assets/gradcam_country_sample.png) | ![City Grad-CAM](assets/gradcam_city_sample.png) |

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare & Balance the Dataset

Place OpenStreetView-5M's `train.csv` and shard directories (`00`–`04`) inside `dataset/`, then run:

```bash
python data/prepare_dataset.py --dataset-dir dataset
python data/balance_dataset.py --dataset-dir dataset --dry-run
python data/balance_dataset.py --dataset-dir dataset --seed 42
```

Pass `--cleanup` to `prepare_dataset.py` if you want unused shard files deleted after sorting.

### 3. Train ResNet-101 Models

```bash
# Train & evaluate at 25%, 50%, and 100% of the training set
python scripts/train_countries.py --dataset-dir dataset --output-dir outputs
python scripts/train_cities.py --dataset-dir dataset --output-dir outputs
```

### 4. Hyperparameter Optimization

All three optimizers share the same CLI interface (`--model`, `--fractions`, `--epochs`, `--final-epochs`, `--tag`, `--dataset-dir`, `--output-dir`):

```bash
# Artificial Bee Colony (best country model)
python scripts/optimize_abc.py --model train_countries --fractions 1.0

# Grid Search (best Portuguese city model)
python scripts/optimize_grid_search.py --model train_cities --tag cities_ --fractions 1.0

# Particle Swarm Optimization
python scripts/optimize_pso.py --model train_countries --fractions 1.0
```

### 5. Run the Gradio App Locally

A hosted demo is already live at **[huggingface.co/spaces/skiessq/GeoLoq](https://huggingface.co/spaces/skiessq/GeoLoq)**.

Model weights (`.pth`) are not committed to this repository. Once trained into `outputs/` (or pointed to via `GEOLOQ_COUNTRY_MODEL` / `GEOLOQ_CITY_MODEL`), launch the web UI locally with:

```bash
python app.py
```

On Hugging Face Spaces ZeroGPU, install `spaces` and keep the two checkpoints alongside `app.py` (or configure the environment variables above).

---

## Project Structure

```text
GeoLoq/
├── app.py                        # Gradio + Grad-CAM inference web app
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
├── assets/                       # Confusion matrices & Grad-CAM samples
├── data/
│   ├── prepare_dataset.py        # OpenStreetView-5M shard curation
│   └── balance_dataset.py        # Reproducible class undersampling
└── scripts/
    ├── train_countries.py        # ResNet-101 19-country trainer & evaluator
    ├── train_cities.py           # ResNet-101 8-PT-city trainer & evaluator
    ├── optimize_abc.py           # Artificial Bee Colony HPO
    ├── optimize_grid_search.py   # Exhaustive Grid Search HPO
    └── optimize_pso.py           # Particle Swarm Optimization HPO
```

---

## License

Released under the [MIT License](LICENSE).
