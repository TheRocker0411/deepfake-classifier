"""Model definition and inference helpers shared by the notebook and the app."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# torchvision's ImageFolder sorts class folders alphabetically, so CIFAKE's
# "FAKE" folder is index 0 and "REAL" is index 1. The model outputs one logit:
# sigmoid(logit) is the probability that the image is REAL.
CLASS_NAMES = ["FAKE", "REAL"]


def build_model(pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with its 1000-class head swapped for a single logit."""
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    return model


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_model(weights_path: str | Path, device: str = "cpu") -> nn.Module:
    """Build the network and load trained weights saved by the notebook."""
    model = build_model(pretrained=False)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, image: Image.Image, device: str = "cpu") -> tuple[str, float]:
    """Return (label, confidence) where label is "REAL" or "FAKE"."""
    x = eval_transform()(image.convert("RGB")).unsqueeze(0).to(device)
    prob_real = torch.sigmoid(model(x)).item()
    if prob_real >= 0.5:
        return "REAL", prob_real
    return "FAKE", 1.0 - prob_real
