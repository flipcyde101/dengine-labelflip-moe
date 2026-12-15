"""Training engine for the routed-model arms of LabelFlipRouted.

RoutedTrainingEngine subclasses dEngine's own TrainingEngine, so the optimizer
(SGD, lr, momentum), early stopping, patience, epochs and validation logic are
exactly the ones LabelFlip uses. Only training_step changes:

    loss = mean cross-entropy(pred.logits, labels) + balance_weight * balance_loss(pred)

For DenseDigitClassifier, balance_loss returns 0, so the dense arm trains
exactly like a plain model under the stock TrainingEngine (checked in
tests/test_routed.py). Early stopping still uses the validation cross-entropy
only, because EarlyStoppingBase scores validation with the model's forward()
logits.
"""
from typing import Tuple

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

from dengine.training_strategies.decorators import register_local_training
from dengine.training_strategies.local_update_strategy import TrainingEngine, training_step_output
from dengine.utils.utils import assert_no_nans

from .models import balance_loss

DEFAULT_BALANCE_WEIGHT = 0.01  # the single-client pilot's weight


def routed_loss(net: Module, images: Tensor, labels: Tensor, loss_func, balance_weight: float) -> Tuple[Tensor, Tensor]:
    """Return (logits, scalar loss) for one batch.

    Models without predict() (for example CNNMnist) fall back to forward(),
    which gives plain cross-entropy.
    """
    if hasattr(net, "predict"):
        prediction = net.predict(images)
        logits = prediction.logits
        extra = balance_loss(prediction)
    else:
        logits = net(images)
        extra = logits.new_zeros(())
    assert_no_nans(logits)
    erm = loss_func(logits, labels)
    loss = torch.nanmean(erm, dim=0) + balance_weight * extra
    return logits, loss


@register_local_training()
class RoutedTrainingEngine(TrainingEngine):
    def __init__(self, *args, balance_weight: float = DEFAULT_BALANCE_WEIGHT, **kwargs):
        super().__init__(*args, **kwargs)
        self._balance_weight = float(balance_weight)

    @property
    def balance_weight(self) -> float:
        return self._balance_weight

    def training_step(
        self,
        net: Module,
        optimizer: Optimizer,
        images: Tensor,
        labels: Tensor,
    ) -> training_step_output:
        net.train()
        device = next(net.parameters()).device
        images = images.to(device)
        labels = labels.to(device)

        output, loss = routed_loss(net, images, labels, self._loss_func, self._balance_weight)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return training_step_output(output=output, reduced_loss=loss.item())
