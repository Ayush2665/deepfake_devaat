import torch
import torch.nn as nn
import torchvision.models as models

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(backbone: str, dropout: float = 0.4) -> nn.Module:
    """Load pretrained backbone and attach custom classifier head."""
    if backbone == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, 2),
        )
    elif backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, 2),
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    return model.to(DEVICE)


def get_target_layer(model, backbone: str):
    """Return the last conv layer for Grad-CAM visualisation."""
    if backbone == "resnet18":
        return model.layer4[-1]
    if backbone == "mobilenet_v2":
        return model.features[-1]
    raise ValueError(f"Unknown backbone: {backbone}")


def load_model(backbone: str, weights_path: str) -> nn.Module:
    """Build model and load saved weights from .pth file."""
    model = build_model(backbone)
    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model
