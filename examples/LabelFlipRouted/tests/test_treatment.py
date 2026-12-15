"""Check the experimental treatment on tiny tensors without downloading data."""

import pytest
import torch

from corruption import (
    CorruptedSupervisedDataset,
    compute_corruption_distribution,
    global_corruption_with_centrality_priority,
)


def dataset(labels, pixels, alpha=1.0):
    return CorruptedSupervisedDataset(
        data=torch.tensor(pixels, dtype=torch.uint8).reshape(-1, 1, 1, 1),
        targets=torch.tensor(labels), use_cache=False, collateral_label=4, alpha=alpha,
    )


def test_blend_preserves_label_and_exhausts_each_donor_once():
    samples = dataset([9, 4, 9], [20, 120, 50], alpha=0.5)
    samples.corrupt_in_place_by_index([0])
    assert samples.data.flatten().tolist() == [70, 120, 50]
    assert samples.targets.tolist() == [9, 4, 9]
    assert samples.is_corrupted.tolist() == [True, False, False]
    assert samples.is_used_partner.tolist() == [False, True, False]
    with pytest.raises(ValueError, match="Not enough unused samples"):
        samples.corrupt_in_place_by_index([2])


def test_hub_first_assignment_respects_global_quota_and_splits(capsys):
    class TwoGroups:
        def nodes_sort_by_neigbors_count(self, reverse):
            return [0, 1] if reverse else [1, 0]

    samples = dataset([9, 9, 9, 9, 4, 4, 4, 4], [1, 2, 3, 4, 90, 100, 110, 120])
    partitions = {
        0: {"train": [0, 4], "validation": [1]},
        1: {"train": [2, 3, 5], "validation": [6, 7]},
    }
    # Both nodes own two 9s, but they own different counts of other digits.
    quota = compute_corruption_distribution([0, 1], samples, partitions, 9, 0.75)
    assert quota == {0: 1.0, 1: 0.5}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        global_corruption_with_centrality_priority(
            samples, None, partitions, TwoGroups(), p=0.75, corruption_target=9,
        )
    # Three of the four 9s must change. Both hub splits come first.
    assert samples.is_corrupted[:2].all()
    assert samples.is_corrupted[2:4].sum().item() == 1
    assert not samples.is_corrupted[4:].any()
    replacements = samples.data[samples.is_corrupted].flatten().tolist()
    assert len(set(replacements)) == 3 and set(replacements) <= {90, 100, 110, 120}
    # A split containing only 4s still reports the absent final class.
    line = next(s for s in capsys.readouterr().out.splitlines() if s.startswith("[node 1][validation]"))
    assert "9:0.0%" in line and "corrupted=0/0 of class 9" in line
