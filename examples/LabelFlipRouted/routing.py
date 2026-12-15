"""Per-node, per-round expert load for the routed model.

RoutingStatsCallback writes two files per node under metrics/<node>/, one row
per communication round, both for the model the node is tested with (the model
after local training, the same one confusion_matrix_test.npy scores):

routing_test_class_by_expert.npy, shape (rounds, n_classes, n_experts)
    Test images by true class and by the expert the router picked. Summing over
    classes gives the test load per expert. It costs no extra inference: a
    forward hook on the router reads the assignments while dEngine's own test
    pass (Client.test) runs.

routing_corrupted_by_expert.npy, shape (rounds, 2, n_experts)
    The node's corrupted samples (label 9, pixels of a 4) by expert. Row 0 is the
    node's training split, row 1 its validation split (LabelFlip corrupts both).
    Only the corrupted samples are run through the model, so the cost is small
    (about 100 images per node balanced, about 5,000 on the hub unbalanced).

For models without a router (DenseDigitClassifier, CNNMnist) the callback does
nothing and writes no files.
"""
import logging
from typing import List, Optional

import numpy as np
import torch
from npy_append_array import NpyAppendArray
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from dengine.callbacks import PeriodicCallback
from dengine.callbacks.decorators import register_callback
from dengine.config.constants import METRICS_DIR_NAME

TEST_FILE = "routing_test_class_by_expert.npy"
CORRUPTED_FILE = "routing_corrupted_by_expert.npy"


def router_of(model) -> Optional[torch.nn.Module]:
    router = getattr(model, "router", None)
    return router if isinstance(router, torch.nn.Module) else None


def class_by_expert(targets: Tensor, experts: Tensor, n_classes: int, n_experts: int) -> np.ndarray:
    """Counts matrix [true class, expert] for one pass."""
    targets = targets.long().cpu()
    experts = experts.long().cpu()
    if targets.shape != experts.shape:
        raise ValueError(f"{len(experts)} router assignments for {len(targets)} samples")
    flat = torch.bincount(targets * n_experts + experts, minlength=n_classes * n_experts)
    return flat.reshape(n_classes, n_experts).numpy().astype(np.int64)


@torch.no_grad()
def expert_counts(model, dataset, indices: List[int], n_experts: int, batch_size: int) -> np.ndarray:
    """Expert counts for dataset[indices] under model.predict (top-1 routing)."""
    counts = np.zeros(n_experts, dtype=np.int64)
    if len(indices) == 0:
        return counts
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    for images, _ in DataLoader(Subset(dataset, indices), batch_size):
        expert = model.predict(images.to(device)).expert
        counts += torch.bincount(expert.cpu(), minlength=n_experts).numpy()
    model.train(was_training)
    return counts


def corrupted_indices(subset: Subset) -> List[int]:
    flags = getattr(subset.dataset, "is_corrupted", None)
    if flags is None:
        return []
    idx = torch.as_tensor(subset.indices, dtype=torch.long)
    return idx[flags[idx]].tolist()


@register_callback()
class RoutingStatsCallback(PeriodicCallback):
    def __init__(self, *args, batch_size: int = 512, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = batch_size
        self._outfolder = self.experiment_configuration.output_directory / f"{METRICS_DIR_NAME}/{self.client.UUID}"
        self._test_file = self._outfolder / TEST_FILE
        self._corrupted_file = self._outfolder / CORRUPTED_FILE
        self._hook = None
        self._assignments: List[Tensor] = []

    def _n_experts(self, model) -> int:
        return router_of(model).out_features

    # Test side: read the router during dEngine's own test pass.
    def test_inference_start(self, current_time: float):
        model = self.client.model
        router = router_of(model)
        if router is None:
            return
        self._assignments = []

        def capture(_module, _inputs, output):
            self._assignments.append(output.argmax(dim=1).detach().cpu())

        self._remove_hook()
        self._hook = router.register_forward_hook(capture)

    def test_inference_end(self, current_time: float, **kwargs):
        if self._hook is None:
            return
        self._remove_hook()
        model = self.client.model
        n_experts = self._n_experts(model)
        targets = self.test_data.targets
        n_classes = int(targets.max().item()) + 1
        experts = torch.cat(self._assignments) if self._assignments else torch.zeros(0, dtype=torch.long)
        self._assignments = []
        matrix = class_by_expert(targets, experts, n_classes, n_experts)
        self._outfolder.mkdir(parents=True, exist_ok=True)
        with NpyAppendArray(self._test_file) as f:
            f.append(matrix[None])
        logging.debug(f"Appended test routing to {self._test_file}")

    def _remove_hook(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    # Training side: the node's corrupted samples, with the trained model.
    def local_training_end(self, current_time: float, *, model=None, training_data=None, validation_data=None, **kwargs):
        if model is None or router_of(model) is None:
            return
        n_experts = self._n_experts(model)
        rows = []
        for split in (training_data, validation_data):
            if split is None:
                rows.append(np.zeros(n_experts, dtype=np.int64))
                continue
            rows.append(expert_counts(model, split.dataset, corrupted_indices(split), n_experts, self.batch_size))
        self._outfolder.mkdir(parents=True, exist_ok=True)
        with NpyAppendArray(self._corrupted_file) as f:
            f.append(np.stack(rows)[None])
