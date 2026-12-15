"""CPU tests for examples/LabelFlipRouted (seconds, not minutes).

Run from the repository root:
    python -m pytest examples/LabelFlipRouted/tests -q
"""
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import Subset, TensorDataset

from LabelFlipRouted import main as routed_main
from LabelFlipRouted.engine import RoutedTrainingEngine, DEFAULT_BALANCE_WEIGHT
from LabelFlipRouted.models import DenseDigitClassifier, SparseDigitClassifier, balance_loss
from LabelFlipRouted.routing import RoutingStatsCallback, TEST_FILE, CORRUPTED_FILE
from dengine.bin.args_parser import SimulationArguments, VerbosityLevel
from dengine.training_strategies.local_update_strategy import TrainingEngine
from dengine.utils.utils import get_output_in_production

DATA_DIR = Path(os.environ.get("LABELFLIP_ROUTED_DATA", Path(__file__).resolve().parents[4] / "data"))
N_EXPERTS = 4


def batch(n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)


def make_engine(cls, data, **kwargs):
    subset = Subset(data, list(range(len(data))))
    return cls(
        training_data=subset, validation_data=subset, scenario=None, client=None,
        training_batch_size=16, validation_batch_size=64, epochs=1,
        optimizer="SGD", lr=0.001, sgd_momentum=0.9, **kwargs,
    )


def sgd(model):
    return torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)


def sim_args(tmp_path, sanity=True):
    return SimulationArguments(
        gpus=[0], torch_num_threads=1, verbosity=VerbosityLevel.silent, seed=123,
        resume_checkpoints=False, dataset_directory=DATA_DIR, sanity_check=sanity,
        output_directory=Path(tmp_path), dump_stdout=False,
    )


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}{i}."))
    else:
        out[prefix[:-1]] = d
    return out


# --------------------------------------------------------------------------- models

@pytest.mark.parametrize("cls", [DenseDigitClassifier, SparseDigitClassifier])
def test_forward_returns_logits_n_by_10(cls):
    torch.manual_seed(0)
    model = cls(dataset=None).eval()
    x, _ = batch(7)
    logits = model(x)
    assert logits.shape == (7, 10)
    assert torch.equal(logits, model.predict(x).logits)


def test_sparse_routes_top1_over_four_experts():
    torch.manual_seed(0)
    model = SparseDigitClassifier(dataset=None).eval()
    pred = model.predict(batch(64)[0])
    assert pred.probabilities.shape == (64, N_EXPERTS)
    assert torch.equal(pred.expert, pred.probabilities.argmax(dim=1))
    assert int(pred.expert.min()) >= 0 and int(pred.expert.max()) < N_EXPERTS


# --------------------------------------------------------------------------- engine

def test_dense_arm_loss_is_plain_cross_entropy_and_matches_stock_engine():
    torch.manual_seed(0)
    data = TensorDataset(*batch(32))
    x, y = batch(16, seed=1)
    plain_model = DenseDigitClassifier(dataset=None)
    routed_model = copy.deepcopy(plain_model)
    expected = F.cross_entropy(copy.deepcopy(plain_model).train()(x), y).item()

    plain, routed = make_engine(TrainingEngine, data), make_engine(RoutedTrainingEngine, data)
    opt_plain, opt_routed = sgd(plain_model), sgd(routed_model)
    for step in range(3):
        a = plain.training_step(plain_model, opt_plain, x, y)
        b = routed.training_step(routed_model, opt_routed, x, y)
        if step == 0:
            assert b.reduced_loss == pytest.approx(expected, abs=1e-6)
        assert b.reduced_loss == pytest.approx(a.reduced_loss, abs=1e-7)
        assert torch.equal(a.output, b.output)
    for (name, p), q in zip(plain_model.named_parameters(), routed_model.parameters()):
        assert torch.equal(p, q), name


def test_sparse_arm_adds_balance_loss_times_001():
    torch.manual_seed(0)
    data = TensorDataset(*batch(32))
    x, y = batch(16, seed=2)
    model = SparseDigitClassifier(dataset=None)
    reference = copy.deepcopy(model)

    reference.train()
    pred = reference.predict(x)
    ce = F.cross_entropy(pred.logits, y)
    bal = balance_loss(pred)
    assert bal.item() > 0.5  # the term is really there for this batch
    expected = ce + 0.01 * bal
    opt_ref = sgd(reference)
    opt_ref.zero_grad()
    expected.backward()
    opt_ref.step()

    engine = make_engine(RoutedTrainingEngine, data)
    assert engine.balance_weight == DEFAULT_BALANCE_WEIGHT == 0.01
    out = engine.training_step(model, sgd(model), x, y)
    assert out.reduced_loss == pytest.approx(expected.item(), abs=1e-6)
    assert out.reduced_loss != pytest.approx(ce.item(), abs=1e-4)
    for (name, p), q in zip(reference.named_parameters(), model.parameters()):
        assert torch.allclose(p, q, atol=1e-7), name


def test_balance_weight_argument_is_used():
    torch.manual_seed(0)
    data = TensorDataset(*batch(32))
    x, y = batch(16, seed=3)
    model = SparseDigitClassifier(dataset=None)
    pred = copy.deepcopy(model).train().predict(x)
    ce, bal = F.cross_entropy(pred.logits, y).item(), balance_loss(pred).item()
    out = make_engine(RoutedTrainingEngine, data, balance_weight=0.5).training_step(
        copy.deepcopy(model), sgd(model), x, y)
    assert out.reduced_loss == pytest.approx(ce + 0.5 * bal, abs=1e-6)


def test_dense_balance_loss_is_zero():
    pred = DenseDigitClassifier(dataset=None).predict(batch(8)[0])
    assert balance_loss(pred).item() == 0.0


# --------------------------------------------------------------------------- configuration

LABELFLIP_PARALLEL_8 = {  # examples/LabelFlip/main.py lines 126 to 130, num_parallel_clients=8
    "scenario.arguments.num_parallel_clients": 8,
    "dataset.train.arguments.use_cache": True,
    "dataset.test.arguments.use_cache": True,
}


@pytest.mark.parametrize("parallel", [1, 8])
def test_cnn_arm_resolves_to_labelflip_config_exactly(tmp_path, parallel):
    args = sim_args(tmp_path)
    original = routed_main.load_labelflip_main().load_configurations(
        args, LABELFLIP_PARALLEL_8 if parallel == 8 else {})
    ours = routed_main.build_configurations(args, "cnn", "both", num_parallel_clients=parallel)
    assert [c.name for c in ours] == [c.name for c in original]
    assert [c.model_dump() for c in ours] == [c.model_dump() for c in original]
    assert ours[0].client.local_model.target == "CNNMnist"
    assert ours[0].client.training_engine.target == "TrainingEngine"


@pytest.mark.parametrize("arm,model", [("dense", "DenseDigitClassifier"), ("sparse", "SparseDigitClassifier")])
def test_routed_arms_change_only_model_engine_and_callbacks(tmp_path, arm, model):
    args = sim_args(tmp_path)
    cnn = routed_main.build_configurations(args, "cnn", num_parallel_clients=8)
    ours = routed_main.build_configurations(args, arm, num_parallel_clients=8)
    for a, b in zip(cnn, ours):
        fa, fb = flatten(a.model_dump()), flatten(b.model_dump())
        changed = {k for k in fa.keys() | fb.keys() if fa.get(k, "<missing>") != fb.get(k, "<missing>")}
        assert changed == {
            "name",
            "client.local_model.target",
            "client.training_engine.target",
            "client.training_engine.arguments.balance_weight",
            "callbacks.4.target",
            "callbacks.4.arguments",
        }
        assert b.client.local_model.target == model
        assert b.client.training_engine.target == "RoutedTrainingEngine"
        assert b.client.training_engine.arguments["balance_weight"] == 0.01
        assert b.name == a.name.replace("CNNMnist", model)
        assert [c.target for c in b.callbacks][:4] == [c.target for c in a.callbacks]
        assert b.callbacks[4].target == "RoutingStatsCallback"


def test_rounds_and_setup_selection(tmp_path):
    args = sim_args(tmp_path)
    both = routed_main.build_configurations(args, "sparse", "both", rounds=2)
    assert [c.name.split(",")[0] for c in both] == ["Unbalanced Corruption", "Balanced Corruption"]
    assert all(c.scenario.arguments["max_communication_rounds"] == 2 for c in both)
    bal = routed_main.build_configurations(args, "sparse", "balanced", rounds=3)
    assert [c.name for c in bal] == ["Balanced Corruption,DecAvg,SparseDigitClassifier"]
    unbal = routed_main.build_configurations(args, "dense", "unbalanced")
    assert [c.name for c in unbal] == ["Unbalanced Corruption,DecAvg,DenseDigitClassifier"]
    assert unbal[0].scenario.arguments["max_communication_rounds"] == 1000
    with pytest.raises(ValueError):
        routed_main.build_configurations(args, "sparse", rounds=0)


def test_cli_flags(tmp_path):
    args, extra = routed_main.parse_args(["--arm", "sparse", "--setup", "balanced", "--rounds", "2",
                                          "--seed", "123", "--num_parallel_clients", "8", "--sanity_check",
                                          "--output_directory", str(tmp_path)])
    assert (extra.arm, extra.setup, extra.rounds, extra.num_parallel_clients) == ("sparse", "balanced", 2, 8)
    assert args.sanity_check and args.seed == 123
    with pytest.raises(SystemExit):
        routed_main.parse_args(["--arm", "sparse", "scenario.arguments.max_communication_rounds=2"])


# --------------------------------------------------------------------------- routing callback

class Corrupted(TensorDataset):
    def __init__(self, x, y, corrupted):
        super().__init__(x, y)
        self.is_corrupted = corrupted


def make_callback(tmp_path, model, test_x, test_y):
    client = SimpleNamespace(UUID=7, model=model)
    cfg = SimpleNamespace(output_directory=Path(tmp_path))
    test_data = TensorDataset(test_x, test_y)
    test_data.targets = test_y
    return RoutingStatsCallback(client=client, scenario=None, test_data=test_data, experiment_configuration=cfg), test_data


def test_routing_callback_counts_test_images_from_dengine_test_pass(tmp_path):
    torch.manual_seed(0)
    model = SparseDigitClassifier(dataset=None)
    x, y = batch(300, seed=4)
    cb, test_data = make_callback(tmp_path, model, x, y)
    expected = np.zeros((10, N_EXPERTS), dtype=np.int64)
    experts = model.eval().predict(x).expert
    for c, e in zip(y.tolist(), experts.tolist()):
        expected[c, e] += 1

    for _ in range(2):
        cb.on_test_inference_start(0)
        get_output_in_production(model, test_data, None, 64)  # what Client.test runs
        cb.on_test_inference_end(0, output=None)
        assert len(model.router._forward_hooks) == 0
    saved = np.load(tmp_path / "metrics" / "7" / TEST_FILE)
    assert saved.shape == (2, 10, N_EXPERTS)
    assert saved.sum(axis=(1, 2)).tolist() == [300, 300]
    assert np.array_equal(saved[0], expected) and np.array_equal(saved[1], expected)


def test_routing_callback_counts_only_corrupted_training_samples(tmp_path):
    torch.manual_seed(0)
    model = SparseDigitClassifier(dataset=None)
    x, y = batch(200, seed=5)
    corrupted = torch.zeros(200, dtype=torch.bool)
    corrupted[::3] = True
    data = Corrupted(x, y, corrupted)
    train, val = Subset(data, list(range(0, 150))), Subset(data, list(range(150, 200)))
    cb, _ = make_callback(tmp_path, model, x, y)

    model.train()
    cb.on_local_training_end(0, model=model, training_data=train, validation_data=val, training_loss=0.0)
    assert model.training  # the callback restores the mode
    saved = np.load(tmp_path / "metrics" / "7" / CORRUPTED_FILE)
    experts = model.eval().predict(x).expert
    for row, idx in enumerate([range(0, 150), range(150, 200)]):
        sel = [i for i in idx if corrupted[i]]
        want = np.bincount(experts[sel].numpy(), minlength=N_EXPERTS)
        assert saved.shape == (1, 2, N_EXPERTS)
        assert np.array_equal(saved[0, row], want)
    assert saved[0].sum() == int(corrupted.sum())


def test_routing_callback_is_silent_for_dense(tmp_path):
    model = DenseDigitClassifier(dataset=None)
    x, y = batch(20)
    cb, test_data = make_callback(tmp_path, model, x, y)
    cb.on_test_inference_start(0)
    get_output_in_production(model, test_data, None, 8)
    cb.on_test_inference_end(0, output=None)
    cb.on_local_training_end(0, model=model, training_data=Subset(test_data, [0]), validation_data=None, training_loss=0.0)
    assert not (tmp_path / "metrics").exists()


# --------------------------------------------------------------------------- common_init on the real engine

@pytest.mark.skipif(not (DATA_DIR / "MNIST" / "raw").exists(), reason="MNIST raw files not found")
@pytest.mark.parametrize("arm", ["sparse"])
def test_all_nodes_start_with_identical_weights(tmp_path, arm):
    from dengine.bin.simulation import load_engine
    args = sim_args(tmp_path)
    cfg = routed_main.build_configurations(args, arm, "unbalanced", rounds=1)[0]
    assert cfg.scenario.arguments["common_init"] is True
    engine = load_engine(args, cfg, verbose=False)
    clients = list(engine.clients.values())
    assert len(clients) == 50
    first = clients[0].model.state_dict()
    for c in clients[1:]:
        assert c.model is not clients[0].model
        sd = c.model.state_dict()
        assert sd.keys() == first.keys()
        assert all(torch.equal(sd[k], first[k]) for k in first), c.UUID
    # Experts are distinct from one another (independent init), so slot k means the same expert everywhere.
    experts = clients[0].model.experts
    assert not torch.equal(experts[0][0].weight, experts[1][0].weight)
    # Every corrupted sample sits in exactly one node's train or validation split.
    from LabelFlipRouted.routing import corrupted_indices
    held = sum(len(corrupted_indices(c.local_training_engine._training_data)) +
               len(corrupted_indices(c.local_training_engine._validation_data)) for c in clients)
    assert held == int(engine.training_data.is_corrupted.sum()) > 5000


def test_debug_flag_matches_labelflip_and_is_off_by_default(tmp_path):
    args = sim_args(tmp_path)
    labelflip_debug = {  # examples/LabelFlip/main.py lines 133 to 136
        "client.arguments.debug_skip_training": True,
        "client.arguments.debug_skip_test": True,
    }
    original = routed_main.load_labelflip_main().load_configurations(args, labelflip_debug)
    ours = routed_main.build_configurations(args, "cnn", debug=True)
    assert [c.model_dump() for c in ours] == [c.model_dump() for c in original]
    plain = routed_main.build_configurations(args, "sparse")[0].client.arguments
    assert "debug_skip_training" not in plain and "debug_skip_test" not in plain
    _, extra = routed_main.parse_args(["--arm", "dense"])
    assert extra.debug is False


def test_one_round_is_allowed(tmp_path):
    cfg = routed_main.build_configurations(sim_args(tmp_path), "dense", "balanced", rounds=1)[0]
    assert cfg.scenario.arguments["max_communication_rounds"] == 1


def test_progress_log_records_rounds_and_restores_scenario(tmp_path):
    import json
    from dengine.scenarios.decorators import BUILTIN_SCENARIOS
    cfg = routed_main.build_configurations(sim_args(tmp_path), "sparse", "balanced", rounds=2)[0]
    cls = BUILTIN_SCENARIOS[cfg.scenario.target]
    before = dict(cls.__dict__)
    with routed_main.progress_log(cfg) as path:
        cls.on_communication_round_end(object(), 0)
        cls.on_communication_round_end(object(), 1)
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["done"], r["total"]) for r in recs] == [(1, 2), (2, 2)]
    assert all(r["round_seconds"] >= 0 and r["config"] == cfg.name for r in recs)
    assert ("run" in cls.__dict__) == ("run" in before)
    assert ("on_communication_round_end" in cls.__dict__) == ("on_communication_round_end" in before)
