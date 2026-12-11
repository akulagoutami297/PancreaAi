"""
CNN Classifier for Pancreatic Tumour Detection
Classifies CT scan slices as: Tumour Present / Not Present
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class TumourCNN(nn.Module):
    """
    Custom CNN for binary tumour classification.
    Architecture: Conv -> BN -> ReLU -> MaxPool (x4) -> FC layers
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 1, dropout: float = 0.5):
        super(TumourCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            #First convolutional layer 3x3 filter slides across entire images looking for pattern
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),#BatchNormalisation because after after convolution the values can be very large or small  so rescales to have mean =0 and std =1
            nn.ReLU(inplace=True),#Replace -ve values to 0 
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # Image size from 256 -> 128

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # 128 -> 64

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # 64 -> 32

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # 32 -> 16
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        return torch.sigmoid(x)


class ResNetClassifier(nn.Module):
    """
    Transfer learning classifier using ResNet50 backbone.
    Supports 1-channel (grayscale) CT inputs.
    """

    def __init__(self, num_classes: int = 1, pretrained: bool = True, freeze_backbone: bool = False):
        super(ResNetClassifier, self).__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Adapt first conv layer for single-channel CT images
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        if freeze_backbone:
            for param in list(backbone.parameters())[:-20]:
                param.requires_grad = False

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


class EfficientNetClassifier(nn.Module):
    """EfficientNet-B3 based classifier for ensemble."""

    def __init__(self, num_classes: int = 1, pretrained: bool = True):
        super(EfficientNetClassifier, self).__init__()

        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)

        # Adapt for single-channel input
        backbone.features[0][0] = nn.Conv2d(1, 40, kernel_size=3, stride=2, padding=1, bias=False)

        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


class EnsembleClassifier(nn.Module):
    """
    Weighted ensemble of ResNet50, EfficientNet-B3, and custom CNN.
    """

    def __init__(self, weights: list = None):
        super(EnsembleClassifier, self).__init__()
        self.resnet = ResNetClassifier()
        self.efficientnet = EfficientNetClassifier()
        self.cnn = TumourCNN()
        self.weights = weights or [0.4, 0.35, 0.25]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.resnet(x)
        p2 = self.efficientnet(x)
        p3 = self.cnn(x)
        return (self.weights[0] * p1 + self.weights[1] * p2 + self.weights[2] * p3)


# ── Grad-CAM ─────────────────────────────────────────────────────────────────

class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNN explainability."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        output = self.model(input_tensor)
        self.model.zero_grad()
        output.backward(torch.ones_like(output))

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.squeeze()
