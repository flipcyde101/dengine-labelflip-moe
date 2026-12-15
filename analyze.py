#!/usr/bin/env python3
"""Verify the bundled results and summarize the two independent studies."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FILES = {"devices.csv", "graph.json", "matched_fits.csv", "rounds.csv", "routing.csv"}
SETUPS = ("unbalanced", "balanced")
ARMS = ("cnn", "dense", "sparse")
METRICS = ("recall4", "f1_4", "recall9", "f1_9")
MODELS = ("dense", "moe", "wide")


class InvalidInput(Exception):
    """An input is missing, damaged, or inconsistent."""


def read_bytes(path):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InvalidInput(f"cannot read {path.name}: {exc.strerror or exc}") from exc


def parse_json(data, name):
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, ValueError) as exc:
        raise InvalidInput(f"{name} is not valid UTF-8 JSON: {exc}") from exc


def verified_inputs():
    provenance = parse_json(read_bytes(ROOT / "provenance.json"), "provenance.json")
    if not isinstance(provenance, dict) or provenance.get("schema_version") != 1 or not isinstance(provenance.get("results"), dict):
        raise InvalidInput("provenance.json must contain a results mapping")
    hashes = provenance["results"]
    if set(hashes) != FILES:
        raise InvalidInput("provenance.json results mapping must name the five expected files")
    data = {}
    for name in sorted(FILES):
        expected = hashes[name]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise InvalidInput(f"invalid SHA-256 in provenance.json for {name}")
        content = read_bytes(ROOT / "results" / name)
        if hashlib.sha256(content).hexdigest() != expected.lower():
            raise InvalidInput(f"SHA-256 mismatch for results/{name}")
        data[name] = content
    return data


def csv_rows(data, name, columns):
    try:
        text = data[name].decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if reader.fieldnames is None or len(reader.fieldnames) != len(columns) or set(reader.fieldnames) != set(columns):
            raise InvalidInput(f"{name}: invalid CSV header")
        rows = []
        for row in reader:
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise InvalidInput(f"{name}:{reader.line_num}: missing or extra CSV value")
            rows.append(row)
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise InvalidInput(f"{name}: invalid UTF-8 CSV: {exc}") from exc


def number(row, field, context, maximum=None, integer=False):
    try:
        value = int(row[field]) if integer else float(row[field])
    except (ValueError, TypeError) as exc:
        raise InvalidInput(f"{context}: invalid {field}") from exc
    if (not integer and not math.isfinite(value)) or value < 0 or (maximum is not None and value > maximum):
        raise InvalidInput(f"{context}: {field} is out of range")
    return value


def graph_info(data):
    graph = parse_json(data["graph.json"], "graph.json")
    if not isinstance(graph, dict) or type(graph.get("hub")) is not int or not isinstance(graph.get("adjacency"), list):
        raise InvalidInput("graph.json: expected a hub and adjacency list")
    hub, adjacency = graph["hub"], graph["adjacency"]
    if len(adjacency) != 50 or hub not in range(50):
        raise InvalidInput("graph.json: expected 50 nodes and a valid hub")
    for node, neighbors in enumerate(adjacency):
        if not isinstance(neighbors, list) or any(type(n) is not int or n not in range(50) or n == node for n in neighbors):
            raise InvalidInput(f"graph.json: invalid neighbors for node {node}")
        if len(neighbors) != len(set(neighbors)):
            raise InvalidInput(f"graph.json: duplicate neighbor for node {node}")
    if any(node not in adjacency[n] for node, neighbors in enumerate(adjacency) for n in neighbors):
        raise InvalidInput("graph.json: adjacency must be symmetric")
    leaves = {node for node, neighbors in enumerate(adjacency) if neighbors == [hub]}
    if len(leaves) != 10:
        raise InvalidInput("graph.json: expected 10 one-link leaves connected to the hub")
    return hub, adjacency, leaves


def network_results(data):
    hub, adjacency, leaves = graph_info(data)
    columns = ("setup", "arm", "node", "role", "first_round", "recall4_pct", "f1_4_pct", "miss4", "fp4", "recall9_pct", "f1_9_pct", "miss9", "fp9")
    devices = {}
    seen = set()
    series = {(setup, arm) for setup in SETUPS for arm in ARMS}
    for row in csv_rows(data, "devices.csv", columns):
        context = "devices.csv"
        key = (row["setup"], row["arm"])
        node = number(row, "node", context, 49, True)
        first = number(row, "first_round", context, 999, True)
        if key not in series or first not in (800, 900) or (key, first, node) in seen:
            raise InvalidInput(f"{context}: unexpected or duplicate setup, arm, window, and node")
        seen.add((key, first, node))
        role = "hub" if node == hub else "leaf" if node in leaves else "other_neighbor" if node in adjacency[hub] else "other"
        if row["role"] != role:
            raise InvalidInput(f"{context}: invalid role for node {node}")
        values = {metric: number(row, metric + "_pct", context, 100) for metric in METRICS}
        for field in ("miss4", "fp4", "miss9", "fp9"):
            number(row, field, context)
        if first == 900:
            devices.setdefault(key, {})[node] = values

    if len(seen) != 600:
        raise InvalidInput("devices.csv needs 50 nodes in each of two windows for all six runs")

    round_columns = ("setup", "arm", "round", *METRICS)
    rounds = {}
    for row in csv_rows(data, "rounds.csv", round_columns):
        context = "rounds.csv"
        key = (row["setup"], row["arm"])
        index = number(row, "round", context, 999, True)
        if key not in series or index in rounds.setdefault(key, {}):
            raise InvalidInput(f"{context}: unexpected or duplicate setup, arm, and round")
        rounds[key][index] = {metric: number(row, metric, context, 1) for metric in METRICS}

    results = []
    for setup in SETUPS:
        for arm in ARMS:
            key = (setup, arm)
            nodes = devices.get(key, {})
            per_round = rounds.get(key, {})
            if set(nodes) != set(range(50)):
                raise InvalidInput(f"devices.csv: {setup}/{arm} needs 50 unique nodes at first_round 900")
            if len(leaves & nodes.keys()) != 10:
                raise InvalidInput(f"devices.csv: {setup}/{arm} needs 10 leaves")
            if set(per_round) != set(range(1000)):
                raise InvalidInput(f"rounds.csv: {setup}/{arm} needs rounds 0 through 999")
            means = {metric: statistics.mean(nodes[node][metric] for node in nodes) for metric in METRICS}
            differences = {metric: abs(means[metric] - 100 * statistics.mean(per_round[i][metric] for i in range(900, 1000))) for metric in METRICS}
            if max(differences.values()) > 0.006:
                raise InvalidInput(f"rounds.csv: {setup}/{arm} disagrees with device means by more than 0.006 percentage points")
            results.append({
                "setup": setup, "arm": arm, "node_count": 50, "leaf_node_count": 10,
                **{metric + "_pct": means[metric] for metric in METRICS},
                "leaf_recall4_pct": statistics.mean(nodes[node]["recall4"] for node in leaves),
                "hub_recall4_pct": nodes[hub]["recall4"],
                "round_mean_max_abs_difference_percentage_points": max(differences.values()),
            })
    return results


def routing_results(data):
    experts = ("expert0", "expert1", "expert2", "expert3")
    groups = {setup: {} for setup in SETUPS}
    for row in csv_rows(data, "routing.csv", ("setup", "round", *experts)):
        setup = row["setup"]
        index = number(row, "round", "routing.csv", 999, True)
        if setup not in groups or index in groups[setup]:
            raise InvalidInput("routing.csv: unexpected or duplicate setup and round")
        shares = {expert: number(row, expert, "routing.csv", 1) for expert in experts}
        if abs(sum(shares.values()) - 1) > 0.001:
            raise InvalidInput(f"routing.csv: expert shares do not sum to one for {setup}, round {index}")
        groups[setup][index] = shares
    for setup, rounds in groups.items():
        if set(rounds) != set(range(1000)):
            raise InvalidInput(f"routing.csv: {setup} needs rounds 0 through 999")
    return [{"setup": setup, "round": 999, "expert_shares_pct": {name: 100 * groups[setup][999][name] for name in experts}} for setup in SETUPS]


def matched_results(data):
    columns = ("cohort", "start", "model", "condition", "tp4", "fp4", "fn4")
    rows = csv_rows(data, "matched_fits.csv", columns)
    if len(rows) != 480:
        raise InvalidInput("matched_fits.csv: expected 480 digit-4 F1 values")
    fits = {}
    for row in rows:
        cohort = number(row, "cohort", "matched_fits.csv", integer=True)
        start = number(row, "start", "matched_fits.csv", integer=True)
        key = (cohort, start, row["model"], row["condition"])
        if row["model"] not in MODELS or row["condition"] not in ("clean", "proxy") or key in fits:
            raise InvalidInput("matched_fits.csv: unexpected or duplicate fit")
        tp, fp, fn = (number(row, name, "matched_fits.csv", integer=True) for name in ("tp4", "fp4", "fn4"))
        if not 1 <= cohort <= 20 or not 1 <= start <= 4 or tp + fn != 1000 or fp > 9000:
            raise InvalidInput("matched_fits.csv has invalid study IDs or digit counts")
        denominator = 2 * tp + fp + fn
        fits[key] = 200 * tp / denominator

    cohorts = {key[0] for key in fits}
    if len(cohorts) != 20:
        raise InvalidInput("matched_fits.csv: expected 20 cohorts")
    losses = {model: [] for model in MODELS}
    cohort_differences = []
    for cohort in sorted(cohorts):
        starts = {key[1] for key in fits if key[0] == cohort}
        if len(starts) != 4 or any((cohort, start, model, condition) not in fits for start in starts for model in MODELS for condition in ("clean", "proxy")):
            raise InvalidInput(f"matched_fits.csv: cohort {cohort} needs four complete matched starts")
        differences = []
        for start in sorted(starts):
            per_model = {model: fits[(cohort, start, model, "clean")] - fits[(cohort, start, model, "proxy")] for model in MODELS}
            for model in MODELS:
                losses[model].append(per_model[model])
            differences.append(per_model["dense"] - per_model["moe"])
        cohort_differences.append(statistics.mean(differences))
    mean = statistics.mean(cohort_differences)
    margin = 2.093024054 * statistics.stdev(cohort_differences) / math.sqrt(20)
    lower, upper = mean - margin, mean + margin
    return {
        "f1_value_count": len(fits), "cohort_count": 20, "starts_per_cohort": 4, "network_node_count": 0,
        "mean_clean_minus_proxy_f1_loss_points": {model: statistics.mean(losses[model]) for model in MODELS},
        "dense_minus_moe_mean_loss_difference_f1_points": mean,
        "dense_minus_moe_95_percent_student_t_interval_f1_points": {"lower": lower, "upper": upper},
        "student_t_degrees_of_freedom": 19, "student_t_critical_value": 2.093024054,
    }


def human_output(result):
    print("Unweighted node averages over the final 100 rounds (%)")
    print(f"{'setup':12} {'arm':8} {'recall4':>9} {'f1_4':>9} {'recall9':>9} {'f1_9':>9} {'leaf r4':>9} {'hub r4':>9}")
    for row in result["network"]["results"]:
        values = [row[name] for name in ("recall4_pct", "f1_4_pct", "recall9_pct", "f1_9_pct", "leaf_recall4_pct", "hub_recall4_pct")]
        print(f"{row['setup']:12} {row['arm']:8}" + "".join(f" {value:9.3f}" for value in values))
    difference = max(row["round_mean_max_abs_difference_percentage_points"] for row in result["network"]["results"])
    print(f"Across six 1,000-round series the largest discrepancy was {difference:.6f} points (limit 0.006).")
    print("\nExpert shares at round 999 (%)")
    for row in result["routing"]:
        print(f"{row['setup']:12} " + "  ".join(f"{name}: {value:.2f}" for name, value in row["expert_shares_pct"].items()))
    matched = result["matched_fits"]
    print("\nMatched study with 480 F1 values across 20 cohorts of four starts each")
    print("Mean F1 loss in points    " + ", ".join(f"{model}: {value:.6f}" for model, value in matched["mean_clean_minus_proxy_f1_loss_points"].items()))
    interval = matched["dense_minus_moe_95_percent_student_t_interval_f1_points"]
    print(f"Dense loss minus MoE loss    {matched['dense_minus_moe_mean_loss_difference_f1_points']:+.6f} points")
    print(f"95% Student t interval (19 df)    [{interval['lower']:+.5f}, {interval['upper']:+.5f}] points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit versioned machine-readable JSON")
    args = parser.parse_args()
    try:
        data = verified_inputs()
        result = {
            "schema_version": 1,
            "verified_result_files": sorted(FILES),
            "network": {"first_round": 900, "last_round": 999, "round_mean_tolerance_percentage_points": 0.006, "results": network_results(data)},
            "routing": routing_results(data),
            "matched_fits": matched_results(data),
        }
    except InvalidInput as exc:
        if args.json:
            print(json.dumps({"schema_version": 1, "error": {"code": "invalid_input", "message": str(exc)}}), file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        human_output(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
