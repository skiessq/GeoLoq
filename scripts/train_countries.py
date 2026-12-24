"""Train and evaluate a ResNet-101 country classifier on street-view imagery.

Fine-tunes the final residual block (``layer4``) and a custom classification head
on top of ImageNet-pretrained ResNet-101 weights across 19 countries. Supports
stratified training-set fraction experiments (e.g., 25%, 50%, 100%) and saves
evaluation plots, Grad-CAM overlays, and model checkpoints.
"""

import argparse
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from torchvision.models import ResNet101_Weights, resnet101

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_PER_COUNTRY = 2000
IMG_SIZE = 224

GPU_TRAIN_TRANSFORM = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

GPU_EVAL_TRANSFORM = T.Compose([
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CountryDataset(Dataset):
    def __init__(self, images_tensor: torch.Tensor, labels: torch.Tensor):
        self.images = images_tensor
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]


def _preload_tensors(paths: list[Path]) -> torch.Tensor:
    n = len(paths)
    tensors = torch.empty((n, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is not None:
            img = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
            tensors[i] = torch.from_numpy(img).permute(2, 0, 1)
    return tensors


def load_country_data(
    dataset_dir: Path = DATASET_DIR,
    max_per_country: int | None = MAX_PER_COUNTRY,
) -> tuple[list[Path], list[str]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    paths: list[Path] = []
    labels: list[str] = []
    country_dirs = sorted(d for d in dataset_dir.iterdir() if d.is_dir())

    for c_dir in country_dirs:
        country = c_dir.name
        imgs = sorted(c_dir.rglob("*.jpg") if country == "PT" else c_dir.glob("*.jpg"))
        if max_per_country and len(imgs) > max_per_country:
            imgs = imgs[:max_per_country]

        for img_path in imgs:
            paths.append(img_path)
            labels.append(country)

    return paths, labels


class CountryResNet101(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.backbone = resnet101(weights=ResNet101_Weights.DEFAULT)

        # Freeze the entire backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze only the final residual stage (layer4)
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        # Replace the classification head
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # Keep running BatchNorm statistics fixed for frozen blocks
            self.backbone.bn1.eval()
            self.backbone.layer1.eval()
            self.backbone.layer2.eval()
            self.backbone.layer3.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


MODEL_CLASS = CountryResNet101


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach().clone())
        )
        self.target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach().clone())
        )

    def generate(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        with torch.enable_grad():
            output = self.model(tensor)
            self.model.zero_grad()
            output[0, class_idx].backward()

        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.relu(torch.sum(weights * self.activations, dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def _loader_kwargs() -> dict:
    workers = 0 if os.name == "nt" else 4
    kwargs = {"num_workers": workers, "pin_memory": DEVICE.type == "cuda"}
    if workers > 0:
        kwargs["persistent_workers"] = True
    return kwargs


def _make_grad_scaler(use_cuda: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_cuda)
    return torch.cuda.amp.GradScaler(enabled=use_cuda)


def prepare_base_data(dataset_dir: Path = DATASET_DIR) -> dict:
    """Load and split the dataset once for reuse across experiments."""
    all_paths, all_labels = load_country_data(
        dataset_dir=dataset_dir, max_per_country=MAX_PER_COUNTRY
    )
    classes = sorted(set(all_labels))
    label_to_idx = {name: idx for idx, name in enumerate(classes)}
    y_all = np.array([label_to_idx[c] for c in all_labels])

    train_paths, test_paths, y_train, y_test = train_test_split(
        all_paths, y_all, test_size=0.20, random_state=42, stratify=y_all
    )
    train_paths, val_paths, y_train, y_val = train_test_split(
        train_paths, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    X_train_full = _preload_tensors(train_paths)
    X_val = _preload_tensors(val_paths)
    X_test = _preload_tensors(test_paths)

    loader_kw = _loader_kwargs()
    val_dataset = CountryDataset(X_val, torch.tensor(y_val, dtype=torch.long))
    test_dataset = CountryDataset(X_test, torch.tensor(y_test, dtype=torch.long))

    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, **loader_kw)

    return {
        "classes": classes,
        "X_train_full": X_train_full,
        "y_train_full": y_train,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "test_dataset": test_dataset,
        "test_paths": test_paths,
    }


def get_data_for_fraction(base_data: dict, train_frac: float = 1.0):
    """Create a stratified training subset while keeping validation and test fixed."""
    X_train_full = base_data["X_train_full"]
    y_train_full = base_data["y_train_full"]

    if train_frac < 1.0:
        indices = np.arange(len(y_train_full))
        sub_idx, _, y_sub, _ = train_test_split(
            indices,
            y_train_full,
            train_size=train_frac,
            random_state=42,
            stratify=y_train_full,
        )
        X_train = X_train_full[sub_idx]
        y_train = y_sub
    else:
        X_train = X_train_full
        y_train = y_train_full

    train_dataset = CountryDataset(X_train, torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, **_loader_kwargs())

    return (
        base_data["classes"],
        train_loader,
        base_data["val_loader"],
        base_data["test_loader"],
        base_data["test_dataset"],
        base_data["test_paths"],
    )


def prepare_data(train_frac: float = 1.0, dataset_dir: Path = DATASET_DIR):
    base_data = prepare_base_data(dataset_dir=dataset_dir)
    return get_data_for_fraction(base_data, train_frac=train_frac)


def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_labels: list[int] = []
    all_probs: list[np.ndarray] = []
    use_cuda = DEVICE.type == "cuda"

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE, non_blocking=True).float().div_(255.0)
            inputs = GPU_EVAL_TRANSFORM(inputs)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                probs = torch.softmax(model(inputs), dim=1)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_probs = np.array(all_probs)
    return y_true, y_probs, np.argmax(y_probs, axis=1)


def train_model(
    learning_rate: float = 1e-3,
    dropout: float = 0.35,
    epochs: int = 20,
    data=None,
    verbose: bool = False,
) -> tuple[nn.Module, float]:
    if data is None:
        data = prepare_data(train_frac=1.0)
    classes, train_loader, val_loader, _, _, _ = data

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    use_cuda = DEVICE.type == "cuda"
    model = CountryResNet101(num_classes=len(classes), dropout=dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = _make_grad_scaler(use_cuda)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            inputs = inputs.to(DEVICE, non_blocking=True).float().div_(255.0)
            inputs = GPU_TRAIN_TRANSFORM(inputs)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        scheduler.step()
        if verbose:
            print(
                f"Epoch {epoch + 1}/{epochs}: Loss={total_loss / len(train_loader):.4f}",
                flush=True,
            )

    y_true, _, y_pred = predict(model, val_loader)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if verbose:
        print(f"Validation macro F1: {f1:.4f}", flush=True)
    return model, f1


def evaluate_test(
    model: nn.Module,
    data,
    prefix: str = "resnet101_baseline_100pct",
    output_dir: Path = OUTPUT_DIR,
) -> float:
    output_dir.mkdir(parents=True, exist_ok=True)
    classes, _, _, test_loader, test_dataset, test_paths = data
    num_classes = len(classes)
    y_test_arr, y_probs, y_preds = predict(model, test_loader)

    cm = confusion_matrix(y_test_arr, y_preds, labels=list(range(num_classes)))
    print("CONFUSION MATRIX:")
    print(cm)

    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues", values_format="d", ax=ax, xticks_rotation=45)
    ax.set_title(f"Confusion Matrix - {prefix}")
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{prefix}.png", dpi=300)
    plt.close(fig)

    test_f1 = f1_score(y_test_arr, y_preds, average="macro", zero_division=0)
    print("CLASSIFICATION REPORT:")
    print(
        classification_report(
            y_test_arr,
            y_preds,
            labels=list(range(num_classes)),
            target_names=classes,
            digits=4,
            zero_division=0,
        )
    )
    print(f"Test macro F1: {test_f1:.4f}")

    specificities = []
    for i in range(num_classes):
        tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificities.append(tn / (tn + fp) if tn + fp > 0 else 0.0)
    print(f"Mean specificity: {np.mean(specificities):.4f}")

    if num_classes > 2:
        y_test_bin = label_binarize(y_test_arr, classes=list(range(num_classes)))
        auc = roc_auc_score(y_test_bin, y_probs, multi_class="ovr", average="macro")
        print(f"Macro AUC (OvR): {auc:.4f}")

    top3_idx = np.argsort(y_probs[0])[::-1][:3]
    print("TOP 3 PREDICTED COUNTRIES (Sample 1):")
    for rank, idx in enumerate(top3_idx, 1):
        print(f"  #{rank} {classes[idx]}: {y_probs[0][idx] * 100:.2f}%")

    # Generate Grad-CAM overlay from the final residual block (layer4[-1])
    sample_tensor, _ = test_dataset[0]
    sample_tensor = GPU_EVAL_TRANSFORM(
        sample_tensor.unsqueeze(0).to(DEVICE).float().div_(255.0)
    )
    target_layer = model.backbone.layer4[-1]
    cam_map = GradCAM(model, target_layer).generate(sample_tensor, int(y_preds[0]))

    raw_sample_img = cv2.imread(str(test_paths[0]))
    if raw_sample_img is not None:
        raw_sample_img = cv2.resize(raw_sample_img, (IMG_SIZE, IMG_SIZE))
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cv2.resize(cam_map, (IMG_SIZE, IMG_SIZE))), cv2.COLORMAP_JET
        )
        overlay = (heatmap * 0.4 + raw_sample_img * 0.6).astype(np.uint8)
        cv2.imwrite(str(output_dir / f"gradcam_{prefix}.png"), overlay)

    return test_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the ResNet-101 19-country geolocation model."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR,
        help="Path to the curated dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for checkpoints, confusion matrices, and Grad-CAM images (default: outputs).",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 1.00],
        help="Training-set fractions to evaluate (e.g., 0.25 0.5 1.0).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_data = prepare_base_data(dataset_dir=args.dataset_dir)
    summary = []

    for frac in args.fractions:
        pct = int(round(frac * 100))
        prefix = f"resnet101_baseline_{pct}pct"
        n_train = int(round(len(base_data["y_train_full"]) * frac))
        print(
            f"\n{'=' * 60}\n"
            f"RESNET-101 COUNTRY BASELINE | TRAIN = {pct}% ({n_train:,} samples)\n"
            f"{'=' * 60}"
        )

        data = get_data_for_fraction(base_data, train_frac=frac)
        model, val_f1 = train_model(
            learning_rate=args.lr,
            dropout=args.dropout,
            epochs=args.epochs,
            data=data,
            verbose=True,
        )

        torch.save(
            {
                "model_state": model.state_dict(),
                "classes": data[0],
                "train_fraction": frac,
                "learning_rate": args.lr,
                "dropout": args.dropout,
            },
            args.output_dir / f"{prefix}.pth",
        )
        test_f1 = evaluate_test(model, data, prefix=prefix, output_dir=args.output_dir)
        summary.append((pct, val_f1, test_f1))

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 60}\nRESNET-101 COUNTRY BASELINE SUMMARY\n{'=' * 60}")
    for pct, val_f1, test_f1 in summary:
        print(f"Train {pct:3d}% -> Val macro F1: {val_f1:.4f} | Test macro F1: {test_f1:.4f}")
