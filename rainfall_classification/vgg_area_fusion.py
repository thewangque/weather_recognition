"""Fuse VGG16 image features with cumulative-area statistics computed before image transforms."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import models
from ultralytics.data.augment import classify_augmentations, classify_transforms

CLASSES = ('Xiaoyu', 'Zhongyu', 'Dayu', 'Baoyu', 'Dabaoyu')
# Thresholds for this project's 0-75 dBZ PNGs built from inverse95 source frames.
GRAY_THRESHOLDS = (52, 86, 119, 153, 187)


def area_statistics(rgb):
    if rgb.shape != (40, 40, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected an original 40x40 RGB uint8 three-frame tile')
    current = rgb[:, :, 2]
    return np.array([(current >= t).mean() for t in GRAY_THRESHOLDS], dtype=np.float32)


class AreaDataset(Dataset):
    def __init__(self, root, split, augment=False, stats_only=False):
        self.stats_only=stats_only
        self.samples = []
        for label, name in enumerate(CLASSES):
            folder = Path(root) / split / name
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            self.samples.extend((p, label) for p in sorted(folder.glob('*.png')))
        if not self.samples:
            raise ValueError('No PNG samples found')
        self.transform = (classify_augmentations(size=224, scale=(1., 1.), hflip=.5, vflip=.5,
                          erasing=0., auto_augment=None, hsv_h=0., hsv_s=0., hsv_v=0.)
                          if augment else classify_transforms(size=224))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            if image.mode != 'RGB':
                raise ValueError(f'Expected an RGB three-frame input: {path}')
            rgb = np.array(image)
        stats = torch.from_numpy(area_statistics(rgb))
        image = torch.zeros(3,1,1) if self.stats_only else self.transform(Image.fromarray(rgb))
        return image, stats, label, str(path)


class AreaFusionModel(nn.Module):
    def __init__(self, mode='fusion', pretrained=True):
        super().__init__()
        if mode not in ('fusion', 'stats', 'vgg'):
            raise ValueError(mode)
        self.mode = mode
        if mode != 'stats':
            network = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
            self.features = network.features
            self.pool = nn.AdaptiveAvgPool2d(1)
        if mode != 'vgg':
            self.stats_mlp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        width = {'fusion':544, 'stats':32, 'vgg':512}[mode]
        self.classifier = (nn.Linear(32, 5) if mode == 'stats' else nn.Sequential(
            nn.Linear(width, 256), nn.ReLU(), nn.Dropout(.2), nn.Linear(256, 5)))

    def forward(self, image, stats):
        if self.mode == 'stats':
            features = self.stats_mlp(stats)
        else:
            features = self.pool(self.features(image)).flatten(1)
            if self.mode == 'fusion':
                features = torch.cat((features, self.stats_mlp(stats)), dim=1)
        return self.classifier(features)
