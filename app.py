"""Interactive Gradio web app for GeoLoq visual geolocation with Grad-CAM overlays.

Runs both locally (after training checkpoints into ``outputs/`` or setting
``GEOLOQ_COUNTRY_MODEL`` / ``GEOLOQ_CITY_MODEL``) and on Hugging Face Spaces ZeroGPU.
"""

import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet101

try:
    import spaces
except ImportError:
    class _LocalSpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _LocalSpacesFallback()

IMG_SIZE = 224
COUNTRY_MODEL_ENV = "GEOLOQ_COUNTRY_MODEL"
CITY_MODEL_ENV = "GEOLOQ_CITY_MODEL"
DEFAULT_COUNTRY_CANDIDATES = [
    Path("outputs/resnet101_abc_100pct.pth"),
    Path("resnet101_abc_100pct.pth"),
]
DEFAULT_CITY_CANDIDATES = [
    Path("outputs/resnet101_cities_grid_100pct.pth"),
    Path("outputs/resnet101_grid_100pct.pth"),
    Path("resnet101_grid_100pct.pth"),
]

EVAL_TRANSFORM = T.Compose([
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class GeoLoqResNet101(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.backbone = resnet101(weights=None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach().clone())
        )
        target_layer.register_full_backward_hook(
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


def _resolve_checkpoint_path(env_var: str, candidates: list[Path]) -> Path:
    env_value = os.environ.get(env_var)
    if env_value:
        return Path(env_value)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_checkpoint(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train the model first or set "
            f"{COUNTRY_MODEL_ENV} / {CITY_MODEL_ENV} to point to your .pth files."
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    dropout = ckpt.get("dropout", 0.35)

    model = GeoLoqResNet101(num_classes=len(classes), dropout=dropout)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    gradcam = GradCAM(model, model.backbone.layer4[-1])
    return model, classes, gradcam


_MODELS_CACHE: dict[str, tuple] = {}


def get_models():
    """Lazily load country and city checkpoints once per process."""
    if not _MODELS_CACHE:
        country_path = _resolve_checkpoint_path(COUNTRY_MODEL_ENV, DEFAULT_COUNTRY_CANDIDATES)
        city_path = _resolve_checkpoint_path(CITY_MODEL_ENV, DEFAULT_CITY_CANDIDATES)
        _MODELS_CACHE["country"] = load_checkpoint(country_path)
        _MODELS_CACHE["city"] = load_checkpoint(city_path)
    return _MODELS_CACHE["country"], _MODELS_CACHE["city"]


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def preprocess(image: np.ndarray, device: torch.device) -> tuple[np.ndarray, torch.Tensor]:
    image_rgb = _ensure_rgb(image)
    img_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
    tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().div_(255.0)
    tensor = EVAL_TRANSFORM(tensor).unsqueeze(0).to(device)
    return img_resized, tensor


def make_overlay(img_rgb: np.ndarray, cam_map: np.ndarray) -> np.ndarray:
    heatmap_bgr = cv2.applyColorMap(
        np.uint8(255 * cv2.resize(cam_map, (IMG_SIZE, IMG_SIZE))), cv2.COLORMAP_JET
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    return (heatmap_rgb * 0.4 + img_rgb * 0.6).astype(np.uint8)


def run_model(model, classes, gradcam, img_resized: np.ndarray, tensor: torch.Tensor):
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    top3_idx = np.argsort(probs)[::-1][:3]
    top3_dict = {classes[i]: float(probs[i]) for i in top3_idx}

    top1_idx = int(top3_idx[0])
    cam_map = gradcam.generate(tensor, top1_idx)
    overlay = make_overlay(img_resized, cam_map)

    return classes[top1_idx], top3_dict, overlay


@spaces.GPU
def predict_geoloq(image):
    if image is None:
        return {}, None, {}, None

    (country_model, country_classes, country_cam), (
        city_model,
        city_classes,
        city_cam,
    ) = get_models()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    country_model.to(device)
    city_model.to(device)

    img_resized, tensor = preprocess(image, device)

    top_country, country_top3, country_overlay = run_model(
        country_model, country_classes, country_cam, img_resized, tensor
    )

    if top_country == "PT":
        _, city_top3, city_overlay = run_model(
            city_model, city_classes, city_cam, img_resized, tensor
        )
    else:
        city_top3, city_overlay = {}, None

    return country_top3, country_overlay, city_top3, city_overlay


def build_demo() -> gr.Interface:
    return gr.Interface(
        fn=predict_geoloq,
        inputs=gr.Image(
            type="numpy",
            sources=["upload", "webcam"],
            label="Upload street-view image or take a photo",
        ),
        outputs=[
            gr.Label(num_top_classes=3, label="Top 3 Countries"),
            gr.Image(label="Grad-CAM (Country)"),
            gr.Label(num_top_classes=3, label="Top 3 Cities (if Portugal)"),
            gr.Image(label="Grad-CAM (PT City)"),
        ],
        title="GeoLoq",
        description=(
            "Predicts the country (and Portuguese city when classified as Portugal) "
            "from a street-view image using fine-tuned ResNet-101 models with Grad-CAM heatmaps."
        ),
    )


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
