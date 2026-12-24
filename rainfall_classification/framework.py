"""Ultralytics classification with cross-entropy and gradient clipping."""

from ultralytics.models.yolo.classify.train import ClassificationTrainer
from ultralytics.nn.tasks import ClassificationModel

import torch
from torch import nn

if __package__:
    from .report_paths import normalize_training_yaml
else:
    from report_paths import normalize_training_yaml
from torch.nn import functional as F


class ClassificationLoss:
    """Compute five-class cross-entropy from training or validation outputs."""

    def __call__(self, preds, batch):
        logits = preds[1] if isinstance(preds, (list, tuple)) else preds
        loss = F.cross_entropy(logits, batch["cls"].view(-1).long())
        return loss, {"loss": loss.detach()}


class RainfallClassificationModel(ClassificationModel):
    """The YOLO26m classifier class used by training and archived checkpoints."""

    def init_criterion(self):
        return ClassificationLoss()


def make_rainfall_trainer(max_grad_norm=10.0):
    class RainfallClassificationTrainer(ClassificationTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            normalize_training_yaml(self.save_dir)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = RainfallClassificationModel(cfg, nc=self.data["nc"], verbose=verbose)
            if weights is not None:
                model.load(weights)
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.p = self.args.dropout
            for parameter in model.parameters():
                parameter.requires_grad = True
            return model

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

    return RainfallClassificationTrainer
