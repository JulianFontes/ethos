"""Bar plots of how often GPT selects each VISPA value, one panel per category.

Reads the output of scripts/experiments/select_values.py (default gpt-6-luna_top3.jsonl) and writes
<input name>.png next to it. Each panel lists every value in its category; a bar is the % of comments where GPT
selected that value. Older files that rank every value (the "ranking" key) are cut to their top --top.

Usage:
    python scripts/plots/plot_value_ranking.py
    python scripts/plots/plot_value_ranking.py --rankings <path to an older full-ranking .jsonl> --top 2
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from ethos.plotting.style import INK, INK2, STYLE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from select_values import load_categories  # noqa: E402  (same category lists as the selection run)

ROOT = Path(__file__).resolve().parents[2]
RANKINGS = ROOT / "data/processed/civil-comments/consensus_n2000_train/value_ranking/gpt-6-luna_top3.jsonl"
BAR = "#3b6fb6"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rankings", type=Path, default=RANKINGS)
    p.add_argument("--top", type=int, default=3, help="cut full rankings to this many (older files)")
    args = p.parse_args()

    rows = [json.loads(line) for line in args.rankings.open()]
    picks = [r.get("selected") or r["ranking"] for r in rows]
    allvals = load_categories()
    cats = list(allvals)
    share = {c: {} for c in cats}
    for pick in picks:
        for c in cats:
            for v in pick[c][:args.top]:
                share[c][v] = share[c].get(v, 0) + 1 / len(rows)

    plt.rcParams.update(STYLE)
    sizes = [len(allvals[c]) for c in cats]
    fig, axes = plt.subplots(len(cats), 1, figsize=(7, 0.32 * sum(sizes) + 1.2 * len(cats)),
                             gridspec_kw={"height_ratios": sizes})
    for ax, c in zip(axes, cats):
        values = sorted(allvals[c], key=lambda v: share[c].get(v, 0))
        pct = [100 * share[c].get(v, 0) for v in values]
        ax.barh(values, pct, color=BAR, height=0.7)
        for y, x in enumerate(pct):
            ax.text(x + 1, y, f"{x:.0f}%", va="center", fontsize=9, color=INK2)
        ax.set_xlim(0, 108)
        ax.set_title(c, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="x", labelbottom=ax is axes[-1])
    axes[-1].set_xlabel(f"% of comments where GPT selected the value ({args.top} per category per comment)")
    fig.suptitle(f"{args.rankings.stem}: VISPA values selected per category ({len(rows)} comments)", x=0.02, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    out = args.rankings.with_suffix(".png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
