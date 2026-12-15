"""Draw the two study figures from the verified measurements, offline."""

import argparse
import csv
import hashlib
import io
import json
import sys
from html import escape
from pathlib import Path

import analyze

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
INK, MUTED, RULE = "#102C42", "#41596A", "#D3DFE4"
BLUE, TEAL, RUST = "#205789", "#007366", "#AB4325"
MODELS = {"cnn": "CNN", "dense": "Dense", "sparse": "Routed"}
WIDTH = 1140
LOSS_CUTOFF = 5  # Exploratory per-start cutoff, separate from the protocol's mean margin.


class Figure:
    """A fixed-size vector page with selectable text, a title and a description."""

    def __init__(self, height, title, summary):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(summary)}</desc>',
            '<g font-family="Arial, Helvetica, sans-serif" font-size="20">',
        ]
        self.box(0, 0, WIDTH, height, "#FFFFFF")
        self.line(0, 2, WIDTH, 2, INK, 4)

    def text(self, x, y, value, size=20, color=INK, bold=False, align="start"):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{align}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=RULE, width=1):
        self.parts.append(
            f'<path d="M{x1:g} {y1:g} L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width}"/>'
        )

    def box(self, x, y, w, h, color, radius=0):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:.4f}" height="{h:g}" rx="{radius}" fill="{color}"/>'
        )

    def bytes(self):
        return ("\n".join(self.parts + ["</g>", "</svg>", ""])).encode("utf-8")


def percent(v):
    return "<0.1%" if 0 < v < 0.1 else f"{v:.1f}%"


def network_chart(rows):
    title = "How often did each model recognize real 4s?"
    groups = [
        ("All 50 participants", "recall4_pct", BLUE),
        ("10 leaves", "leaf_recall4_pct", TEAL),
        ("Hub", "hub_recall4_pct", RUST),
    ]
    setups = {"unbalanced": "Most 9s at the hub", "balanced": "9s spread evenly"}
    by_run = {(r["setup"], r["arm"]): r for r in rows}
    desc = ["Digit 4 recall, in order for the entire network, ten leaves and the hub."]
    for (setup, arm), row in by_run.items():
        values = ", ".join(percent(row[k]) for _, k, _ in groups)
        desc.append(f"{setups[setup]}, {MODELS[arm]} {values}.")
    page = Figure(650, title, " ".join(desc))
    page.text(30, 40, "01     NETWORK EXPERIMENT", 18, TEAL, True)
    page.text(1110, 40, "MNIST    /    Seed 123", 18, MUTED, False, "end")
    page.text(30, 88, title, 34, INK, True)
    page.text(30, 125, "Recall after local training, averaged over rounds 900 to 999. Each bar runs from 0% to 100%.", 21, MUTED)
    for j, (label, _, color) in enumerate(groups):
        page.text(188 + j * 317, 176, label, 23, color, True)
    page.line(30, 191, 1110, 191)
    for group, (setup, heading) in enumerate(setups.items()):
        y = 222 + group * 194
        page.text(30, y, heading, 21, INK, True)
        for i, (arm, label) in enumerate(MODELS.items()):
            baseline = y + 42 * (i + 1)
            row = by_run[setup, arm]
            page.text(30, baseline, label, 22)
            for j, (_, metric, color) in enumerate(groups):
                x, score = 188 + j * 317, row[metric]
                page.box(x, baseline - 15, 198, 14, "#E6EDF1")
                page.box(x, baseline - 15, 198 * score / 100, 14, color)
                page.text(x + 288, baseline, percent(score), 22, INK, True, "end")
        page.line(30, y + 152, 1110, y + 152)
    page.text(30, 604, "The ten leaves connect only to the hub. Both groups are part of the 50-participant average.", 20, MUTED)
    page.text(30, 632, "Each setup used one run per model. The network runs have no clean comparison runs.", 20, MUTED)
    return page.bytes()


def start_categories(data):
    """Count loss >= 5 in the paired dense and expert fits using unrounded F1."""
    cells = {}
    for row in csv.DictReader(io.StringIO(data["matched_fits.csv"].decode("utf-8-sig"))):
        key = int(row["cohort"]), int(row["start"])
        tp, fp, fn = (int(row[k]) for k in ("tp4", "fp4", "fn4"))
        cells.setdefault(key, {})[row["model"], row["condition"]] = 200 * tp / (2 * tp + fp + fn)

    def flagged(fits, model):
        return fits[model, "clean"] - fits[model, "proxy"] >= LOSS_CUTOFF

    return {key: (flagged(fits, "dense"), flagged(fits, "moe")) for key, fits in cells.items()}


def signed(v):
    return f"{v:+.3f}".replace("-", "−")


def matched_chart(summary, categories):
    protocol = (ROOT / "matched-protocol.json").read_bytes()
    source = json.loads((ROOT / "provenance.json").read_bytes())["matched_study"]
    if hashlib.sha256(protocol).hexdigest() != source["sha256"]:
        raise analyze.InvalidInput("SHA-256 mismatch for matched-protocol.json")
    margin = json.loads(protocol)["minimum_practical_difference_pp"]
    estimate = summary["dense_minus_moe_mean_loss_difference_f1_points"]
    bounds = summary["dense_minus_moe_95_percent_student_t_interval_f1_points"]
    lo, hi = bounds["lower"], bounds["upper"]
    if not (-3 < lo <= estimate <= hi < 3 and margin == 2):
        raise analyze.InvalidInput("matched results fall outside the version 1 figure range")
    styles = [
        ((True, True), "B", "Both", RUST),
        ((True, False), "D", "Dense only", BLUE),
        ((False, True), "E", "Experts only", TEAL),
        ((False, False), "·", "Neither", "#E7EEF2"),
    ]
    counts = {key: list(categories.values()).count(key) for key, *_ in styles}
    title = "How much did F1 for digit 4 change?"
    desc = f"Mean dense loss minus expert loss {signed(estimate)}. 95% interval {signed(lo)} to {signed(hi)}. "
    desc += f"At least {LOSS_CUTOFF} points of loss by matched start. "
    desc += ". ".join(f"{label} {counts[key]}" for key, _, label, _ in styles)
    page = Figure(824, title, desc)
    page.text(30, 40, "02     MATCHED EXPERIMENT", 18, TEAL, True)
    page.text(1110, 40, "20 cohorts    /    4 starts each", 18, MUTED, False, "end")
    page.text(30, 88, title, 34, INK, True)
    page.text(30, 126, "Mean loss in the dense model minus mean loss in the four-expert model, in F1 points.", 21, MUTED)
    page.text(30, 178, f"Mean   {signed(estimate)}", 25, BLUE, True)
    page.text(1110, 178, f"95% interval   {signed(lo)} to {signed(hi)}", 23, BLUE, True, "end")

    def x(v):
        return WIDTH / 2 + 166 * v

    page.box(x(-margin), 203, x(margin) - x(-margin), 80, "#E0F3EF")
    for tick in range(-3, 4):
        page.line(x(tick), 203, x(tick), 283, TEAL if abs(tick) == margin else MUTED if tick == 0 else RULE, 2)
        page.text(x(tick), 311, f"{tick:+d}".replace("-", "−") if tick else "0", 20, MUTED, False, "middle")
    page.line(x(lo), 243, x(hi), 243, BLUE, 7)
    for v in (lo, hi):
        page.line(x(v), 228, x(v), 258, BLUE, 4)
    page.parts.append(f'<circle cx="{x(estimate):g}" cy="243" r="12" fill="{BLUE}" stroke="white" stroke-width="3"/>')
    page.text(30, 351, "Experts lost more", 20, MUTED)
    page.text(570, 351, "Shading marks the ±2-point margin", 20, TEAL, True, "middle")
    page.text(1110, 351, "Dense lost more", 20, MUTED, False, "end")
    page.line(30, 380, 1110, 380)
    page.text(30, 425, f"Which starts lost at least {LOSS_CUTOFF} points?", 28, INK, True)
    page.text(30, 462, "Each cell compares the two models with their own clean runs. Each column is one cohort.", 21, MUTED)
    page.text(30, 505, "Start", 18, MUTED, True)
    for cohort in range(1, 21):
        cx = 134 + (cohort - 1) * 50
        page.text(cx, 505, cohort, 18, MUTED, False, "middle")
        for start in range(1, 5):
            cy = 535 + (start - 1) * 41
            if cohort == 1:
                page.text(52, cy + 6, start, 20, INK, True, "middle")
            key = categories[cohort, start]
            _, mark, _, color = next(s for s in styles if s[0] == key)
            page.box(cx - 22, cy - 18, 44, 36, color, 3)
            page.text(cx, cy + 7, mark, 20, "white" if any(key) else MUTED, True, "middle")
    for j, (key, mark, label, color) in enumerate(styles):
        left = 30 + j * 274
        page.box(left, 706, 36, 32, color, 3)
        page.text(left + 18, 729, mark, 20, "white" if any(key) else MUTED, True, "middle")
        page.text(left + 48, 729, f"{label}   {counts[key]}", 21, INK, True)
    page.line(30, 759, 1110, 759)
    page.text(30, 796, "The 5-point cutoff is exploratory. The ±2-point margin applies only to the mean difference above.", 20, MUTED)
    return page.bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="replace the two generated SVGs")
    mode.add_argument("--check", action="store_true", help="verify existing SVGs without writing (default)")
    args = parser.parse_args()
    try:
        data = analyze.verified_inputs()
        images = {
            "network.svg": network_chart(analyze.network_results(data)),
            "matched.svg": matched_chart(analyze.matched_results(data), start_categories(data)),
        }
        if args.write:
            OUT.mkdir(exist_ok=True)
        for name, expected in images.items():
            path = OUT / name
            if args.write:
                path.write_bytes(expected)
            elif not path.is_file() or path.read_bytes() != expected:
                raise analyze.InvalidInput(f"missing or stale {name}, review inputs before using --write")
    except (analyze.InvalidInput, OSError, KeyError, ValueError, TypeError) as exc:
        print(f"figure_error: {exc}", file=sys.stderr)
        return 2
    print("Wrote both figures." if args.write else "Both figures match the saved data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
