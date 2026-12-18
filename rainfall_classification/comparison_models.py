"""Torchvision baselines using the Ultralytics training and evaluation pipeline."""

import torch
from torch import nn
from torchvision import models
from ultralytics.nn.tasks import ClassificationModel

from framework import ClassificationLoss, make_rainfall_trainer

ARCHITECTURES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
    "mobilenetv3": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V1),
    "vgg16_small": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
}


class ComparisonClassificationModel(ClassificationModel):
    """The Torchvision classifier class used by training and archived checkpoints."""

    def __init__(self, architecture, nc=5, pretrained=True, dropout=0.2):
        nn.Module.__init__(self)
        constructor, weights = ARCHITECTURES[architecture]
        network = constructor(weights=weights if pretrained else None)
        if architecture == "resnet50":
            network.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(network.fc.in_features, nc))
        elif architecture == "densenet121":
            network.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(network.classifier.in_features, nc))
        elif architecture == "mobilenetv3":
            network.classifier[-1] = nn.Linear(network.classifier[-1].in_features, nc)
            network.classifier[2].p = dropout
        else:
            # Keep VGG16's 13 convolution layers and use a small classification head.
            network.avgpool = nn.AdaptiveAvgPool2d(1)
            network.classifier = nn.Sequential(
                nn.Linear(512, 256), nn.ReLU(inplace=True),
                nn.Dropout(dropout), nn.Linear(256, nc),
            )
        self.model = nn.Sequential(network)
        self.architecture = architecture
        self.yaml = {"nc": nc, "channels": 3}
        self.nc = nc
        self.save = []
        self.stride = torch.tensor([32.0])
        self.criterion = None

    def predict(self, x, *args, **kwargs):
        logits = self.model(x)
        return logits if self.training else (logits.softmax(1), logits)

    def init_criterion(self):
        return ClassificationLoss()

    def fuse(self, verbose=True):
        return self


def make_comparison_trainer(architecture, pretrained):
    base = make_rainfall_trainer()

    class ComparisonTrainer(base):
        def setup_model(self):
            self.model = ComparisonClassificationModel(
                architecture, self.data["nc"], pretrained, self.args.dropout,
            )
            return None

    return ComparisonTrainer
