"""
Benchmark the detectors on the calibration corpora: the numbers behind the README table.

Scores every paragraph in corpora/{human,ai,human-tech,ai-tech} with Vanguard
and, unless --no-bino, the Binoculars gemma MLX pair. Prints AUROC (needs no
threshold, the fair comparison) and the flag rates at the shipped cutoffs, per
genre. Use it to test the next candidate model against the current one.

    uv run --with-editable . python tools/benchmark.py
    uv run --with-editable . python tools/benchmark.py --no-bino

Binoculars' thresholds were fitted on these same paragraphs, so its flag rates
are in-sample. Vanguard's cutoffs are not fitted here.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

CORPORA = Path(__file__).resolve().parent.parent / "corpora"
FOLDERS = [("human", "human", "humanities"), ("ai", "ai", "humanities"),
           ("human-tech", "human", "tech"), ("ai-tech", "ai", "tech")]


def auroc(human_scores, ai_scores):
    """Chance a random AI paragraph scores higher than a random human one (ties count half)."""
    wins = 0.0
    for a in ai_scores:
        for h in human_scores:
            if a > h:
                wins += 1
            elif a == h:
                wins += 0.5
    return wins / (len(ai_scores) * len(human_scores))


def print_table(title, rows, detectors):
    humans = [r for r in rows if r["label"] == "human"]
    ais = [r for r in rows if r["label"] == "ai"]
    print(f"\n## {title} ({len(humans)} human, {len(ais)} AI)\n")
    print("| detector | AUROC | human red | AI red |")
    print("|---|---|---|---|")
    for name in detectors:
        # each detector stores (score where higher = more AI, red?)
        area = auroc([r[name][0] for r in humans], [r[name][0] for r in ais])
        false_red = sum(r[name][1] for r in humans)
        caught = sum(r[name][1] for r in ais)
        print(f"| {name} | {area:.3f} | {false_red}/{len(humans)} | {caught}/{len(ais)} |")


def main():
    ap = argparse.ArgumentParser(description="Benchmark the detectors on corpora/.")
    ap.add_argument("--no-bino", action="store_true", help="Vanguard only (skips the ~6GB MLX pair)")
    args = ap.parse_args()

    from aidetect import detect
    from aidetect.segments import RED

    device = detect.pick_device()
    tokenizer, model = detect.load_model(device)
    detectors = ["Vanguard"]
    if not args.no_bino:
        from aidetect import binoculars
        b_tok, observer, performer = binoculars.load_pair_mlx("gemma")
        thresholds = {"humanities": binoculars.load_saved("gemma", "mlx")["threshold"],
                      "tech": binoculars.load_saved("gemma", "mlx", "tech")["threshold"]}
        detectors.append("Binoculars")

    rows = []
    for folder, label, genre in FOLDERS:
        for path in sorted((CORPORA / folder).glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            vanguard = detect.score_text(text, tokenizer, model, device)
            row = {"label": label, "genre": genre, "Vanguard": (vanguard, vanguard >= RED)}
            if not args.no_bino:
                bino = binoculars.score_text(text, b_tok, observer, performer, None, backend="mlx")
                # lower = more AI for Binoculars, so negate it for AUROC
                row["Binoculars"] = (-bino, bino < thresholds[genre])
            rows.append(row)
        print(f"scored {folder}")

    print_table("All", rows, detectors)
    print_table("Humanities", [r for r in rows if r["genre"] == "humanities"], detectors)
    print_table("Technical", [r for r in rows if r["genre"] == "tech"], detectors)


if __name__ == "__main__":
    assert auroc([0, 1], [2, 3]) == 1.0 and auroc([2, 3], [0, 1]) == 0.0 and auroc([1], [1]) == 0.5
    main()
