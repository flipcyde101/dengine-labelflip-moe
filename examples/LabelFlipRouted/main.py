"""LabelFlip with Dillon's dense and routed digit classifiers.

Reuses examples/LabelFlip/main.py load_configurations(simulation_args, overrides)
unchanged, so data, graph, partitioning, corruption and training settings are
Samuele's. Per arm, only these keys are added to the overrides:

    cnn     nothing (stock CNNMnist and TrainingEngine: LabelFlip's own config)
    dense   client.local_model.target = DenseDigitClassifier
    sparse  client.local_model.target = SparseDigitClassifier
            and, for dense and sparse:
            client.training_engine.target = RoutedTrainingEngine
            client.training_engine.arguments.balance_weight = 0.01
            callbacks = dEngine's core callbacks + RoutingStatsCallback

scenario.arguments.max_communication_rounds is set from --rounds (default 1000,
the value LabelFlip already uses). Each configuration runs through dEngine's
run_simulation, so --sanity_check works.

Examples (from this folder):
    python main.py --arm sparse --setup both --seed 123 --num_parallel_clients 8 --dataset_directory <data> --output_directory <out>
    python main.py --arm dense --setup balanced --rounds 2 --seed 123 --num_parallel_clients 8
    python main.py --arm cnn --sanity_check --seed 123
"""
import importlib.util
import json
import os
import sys
import time
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")  # dEngine's graph dump; the uv Python has no Tk

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
LABELFLIP_DIR = EXAMPLES / "LabelFlip"
# Run as a script, this folder is sys.path[0]; drop it so models.py and engine.py
# are only ever imported as LabelFlipRouted.* (dEngine rejects double registration).
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != HERE]
for _p in (str(EXAMPLES), str(LABELFLIP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402
import torch  # noqa: E402

import LabelFlipRouted  # noqa: E402,F401  (registers models, engine and callback)
from dengine.bin.args_parser import cli_argument_parser  # noqa: E402
from dengine.bin.simulation import run_simulation, SimulationArguments  # noqa: E402
from dengine.config.builtins import BUILTINS  # noqa: E402
from dengine.scenarios.decorators import BUILTIN_SCENARIOS  # noqa: E402

ARMS = {
    "cnn": None,
    "dense": "DenseDigitClassifier",
    "sparse": "SparseDigitClassifier",
}
SETUPS = {"unbalanced": "Unbalanced Corruption", "balanced": "Balanced Corruption"}
DEFAULT_ROUNDS = 1000
BALANCE_WEIGHT = 0.01
PROGRESS_FILE = "routed_progress.jsonl"
SUMMARY_FILE = "routed_run_summary.json"


def load_labelflip_main():
    """Import examples/LabelFlip/main.py under a private name (it imports `corruption` top-level)."""
    name = "labelflip_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, LABELFLIP_DIR / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def core_callbacks() -> List[Dict[str, Any]]:
    with open(BUILTINS.CORE.CORE, "r") as f:
        return list(yaml.safe_load(f)["callbacks"])


def arm_overrides(arm: str) -> Dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARMS)}")
    if ARMS[arm] is None:
        return {}
    return {
        "client.local_model.target": ARMS[arm],
        "client.training_engine.target": "RoutedTrainingEngine",
        "client.training_engine.arguments.balance_weight": BALANCE_WEIGHT,
        "callbacks": core_callbacks() + [{"target": "RoutingStatsCallback"}],
    }


def runtime_overrides(num_parallel_clients: int = 1, debug: bool = False) -> Dict[str, Any]:
    """Same flags as examples/LabelFlip/main.py main()."""
    overrides: Dict[str, Any] = {}
    if num_parallel_clients > 1:
        overrides.update({
            "scenario.arguments.num_parallel_clients": num_parallel_clients,
            "dataset.train.arguments.use_cache": True,
            "dataset.test.arguments.use_cache": True,
        })
    if debug:
        overrides.update({
            "client.arguments.debug_skip_training": True,
            "client.arguments.debug_skip_test": True,
        })
    return overrides


def build_configurations(
    simulation_args: SimulationArguments,
    arm: str,
    setup: str = "both",
    rounds: int = DEFAULT_ROUNDS,
    num_parallel_clients: int = 1,
    debug: bool = False,
):
    if rounds < 1:
        raise ValueError("--rounds must be at least 1")
    overrides = runtime_overrides(num_parallel_clients, debug)
    overrides["scenario.arguments.max_communication_rounds"] = rounds
    overrides.update(arm_overrides(arm))
    configurations = load_labelflip_main().load_configurations(simulation_args, overrides)
    if setup == "both":
        return configurations
    if setup not in SETUPS:
        raise ValueError(f"Unknown setup {setup!r}")
    return [c for c in configurations if c.name.startswith(SETUPS[setup] + ",")]


@contextmanager
def progress_log(cfg):
    """Append one JSON line per finished communication round to <output>/routed_progress.jsonl.

    Wraps the scenario class's run() and on_communication_round_end() for the
    duration of one configuration and restores them afterwards. No dEngine file
    is changed and the training itself is untouched.
    """
    cls = BUILTIN_SCENARIOS[cfg.scenario.target]
    total = int((cfg.scenario.arguments or {}).get("max_communication_rounds", 0))
    path = cfg.output_directory / PROGRESS_FILE
    saved = {k: cls.__dict__[k] for k in ("run", "on_communication_round_end") if k in cls.__dict__}
    original_run, original_end = cls.run, cls.on_communication_round_end
    state = {"last": time.time()}  # reset again when run() starts

    def write(record):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def run(self):
        state["last"] = time.time()
        write({"event": "start", "config": cfg.name, "total": total, "t": state["last"]})
        return original_run(self)

    def on_communication_round_end(self, round_idx):
        original_end(self, round_idx)
        now = time.time()
        write({"event": "round", "config": cfg.name, "done": round_idx + 1, "total": total,
               "round_seconds": round(now - state["last"], 3), "t": now})
        state["last"] = now

    cls.run = run
    cls.on_communication_round_end = on_communication_round_end
    try:
        yield path
    finally:
        for k in ("run", "on_communication_round_end"):
            if k in saved:
                setattr(cls, k, saved[k])
            else:
                delattr(cls, k)


def run_configuration(simulation_args: SimulationArguments, cfg) -> Dict[str, Any]:
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    with progress_log(cfg):
        run_simulation(simulation_args, cfg, verbose=False)
    summary = {
        "config": cfg.name,
        "output_directory": str(cfg.output_directory),
        "sanity_check": simulation_args.sanity_check,
        "rounds": (cfg.scenario.arguments or {}).get("max_communication_rounds"),
        "seconds_total": round(time.time() - started, 2),
        "cuda": cuda,
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1) if cuda else None,
    }
    if not simulation_args.sanity_check:
        (cfg.output_directory / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=sorted(ARMS), required=True,
                        help="cnn: LabelFlip's CNNMnist and stock engine; dense or sparse: Dillon's classifiers.")
    parser.add_argument("--setup", choices=["balanced", "unbalanced", "both"], default="both",
                        help="Which LabelFlip configuration(s) to run (default both, unbalanced first, as LabelFlip).")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help=f"Communication rounds (default {DEFAULT_ROUNDS}, LabelFlip's value).")
    parser.add_argument("--num_parallel_clients", type=int, default=1,
                        help="Number of clients to run in parallel in each simulation (default: 1).")
    parser.add_argument("--debug", action="store_true",
                        help="Sets client.arguments.debug_skip_training and debug_skip_test, as LabelFlip does.")
    if argv is not None:
        old_argv, sys.argv = sys.argv, [sys.argv[0], *argv]
    try:
        simulation_args, _ = cli_argument_parser(parser)
        extra = parser.parse_args()  # strict: no dotlist overrides, the arms are fixed
    finally:
        if argv is not None:
            sys.argv = old_argv
    return simulation_args, extra


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    simulation_args, extra = parse_args(argv)
    configurations = build_configurations(
        simulation_args, extra.arm, extra.setup, extra.rounds, extra.num_parallel_clients, extra.debug
    )
    for cfg in configurations:
        try:
            summary = run_configuration(simulation_args, cfg)
        except KeyboardInterrupt:
            return 130
        except Exception as e:
            raise RuntimeError(f"Config {cfg.name} failed: {e}") from e
        print("ROUTED_RUN_DONE " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
