"""Generate the two PressCone submission figures.

Outputs:
  - figures/fig1_presscone.png  (Hero: Match 2006229, 06:13, M. Tilio wide press trap)
  - figures/fig2_validation.png (20-Match Validation: Matched Medium Pressure + Shapley Credit Split)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from presscone import PressConeConfig, press_cone
from presscone.data import extract_possession_snapshots, load_match, resolve_cup_dir
from presscone.viz import plot_presscone_hero

FROZEN_CFG = PressConeConfig()

# Palette matched to the PressCone video
PALETTE = {
    "paper": "#F8F7F3",
    "panel": "#FFFFFF",
    "ink": "#1E242B",
    "muted": "#5A6570",
    "border": "#D8DDD8",
    "grid": "#E7EAE6",
    "open": "#2FA87E",      # Open escape routes
    "lead": "#E86853",      # Leading defender (coral)
    "support": "#2E93C9",   # Supporting defenders (blue)
    "boundary": "#64748B",  # Touchline (slate grey)
    "gold": "#C58B1B",      # Highlight / lift callout
    "gold_bg": "#FDF5E4",
}


def make_figure_1(out_path: Path) -> None:
    """Render Figure 1: Marco Tilio (Match 2006229, 06:13) pitch + escape dial + Shapley credit."""
    mid, eid = 2006229, "8_66"
    m = load_match(mid)
    cup_root = resolve_cup_dir()
    meta = json.loads((cup_root / "matches" / str(mid) / f"{mid}_match.json").read_text())
    pmap = {int(p["id"]): p.get("short_name", str(p["id"])) for p in meta["players"]}
    ev = pd.read_csv(cup_root / "matches" / str(mid) / f"{mid}_dynamic_events.csv", low_memory=False)
    r = ev[ev["event_id"] == eid].iloc[0]

    po = ev[
        (ev["event_type"] == "passing_option")
        & (ev["associated_player_possession_event_id"] == eid)
        & (ev["passing_option_at_player_possession_start"] == True)
    ]
    po_names = [pmap.get(int(pid), str(pid)) for pid in po["player_id"].tolist()]

    snaps = [s for s in extract_possession_snapshots(m, eval_offset_frames=0, min_d_min=1.5) if s["event_id"] == eid]
    s = snaps[0]

    cfg = PressConeConfig(**{**FROZEN_CFG.__dict__, "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"]})
    res = press_cone(
        s["carrier_xy"], s["carrier_v"], s["def_xy"], s["def_v"],
        passes_xy=s["passes_xy"], passes_xt=s["passes_xt"], config=cfg,
    )
    def_labels = [pmap.get(int(pid), str(pid)) for pid in s["def_ids"]]
    carrier_name = pmap.get(int(r["player_id"]), "M. Tilio")

    plot_presscone_hero(
        s["carrier_xy"], s["carrier_v"], s["def_xy"], s["def_v"], s["def_det"],
        def_labels, res, cfg,
        passes_xy=s["passes_xy"],
        pass_labels=po_names[: len(s["passes_xy"])],
        carrier_name=carrier_name,
        match_subtitle="SkillCorner Match 2006229 · Melbourne City vs. Macarthur FC (06:13) · Nearest defender: 3.7 m",
        outcome_note="Observed outcome:\nBackward pass to\nN. Atkinson",
        save_path=str(out_path),
        dpi=240,
    )
    print(f"Saved Figure 1 -> {out_path}")


def make_figure_2(out_path: Path, results_path: Path = Path("outputs/evaluation_results.json")) -> None:
    """Render Figure 2: Unified validation graphic (matched medium pressure → tight-press credit split)."""
    res = json.loads(results_path.read_text())
    mp = res["medium_pressure_comparison"]
    room, lim = mp["room"], mp["limited"]
    cr = res["tight_press_credit_split"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.9,
        }
    )

    fig = plt.figure(figsize=(13.6, 5.7), facecolor=PALETTE["paper"])

    # Single unified white card holding both linked views (drawn behind axes)
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    bg_ax.set_axis_off()
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.add_patch(
        patches.FancyBboxPatch(
            (0.032, 0.115), 0.936, 0.705,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            facecolor=PALETTE["panel"], edgecolor=PALETTE["border"], linewidth=1.0, zorder=0,
        )
    )
    # Subtle vertical divider + gentle right-pointing connector arrow inside the unified card
    bg_ax.plot([0.492, 0.492], [0.155, 0.780], color=PALETTE["grid"], linewidth=1.2, zorder=1)
    bg_ax.annotate(
        "", xy=(0.514, 0.515), xytext=(0.470, 0.515),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["lead"], lw=1.8, alpha=0.65),
        zorder=2,
    )

    # Overall title & subtitle
    fig.text(
        0.036, 0.928,
        "Fewer escape routes, over 3× more backpasses — and one-third of credit goes beyond the first presser",
        fontsize=14.0, fontweight="bold", color=PALETTE["ink"],
    )
    fig.text(
        0.036, 0.868,
        f"Official SkillCorner open data · All {res['n_matches']} A-League matches · Completed passes labelled \"Medium Pressure\" by SkillCorner (n = {room['completed'] + lim['completed']}, forward option available)",
        fontsize=10.0, color=PALETTE["muted"],
    )

    # =========================================================================
    # Left half: Backpass rate under identical SkillCorner medium pressure
    # =========================================================================
    ax_a = fig.add_axes([0.095, 0.215, 0.365, 0.505], zorder=2)
    ax_a.set_facecolor("none")
    for spine in ("top", "right"):
        ax_a.spines[spine].set_visible(False)

    rates = [100.0 * room["rate"], 100.0 * lim["rate"]]
    yerr_lo = [rates[0] - 100.0 * room["ci_low"], rates[1] - 100.0 * lim["ci_low"]]
    yerr_hi = [100.0 * room["ci_high"] - rates[0], 100.0 * lim["ci_high"] - rates[1]]
    xs = [0.0, 1.0]
    bar_colors = [PALETTE["open"], PALETTE["lead"]]

    ax_a.yaxis.grid(True, linestyle="--", alpha=0.75, color=PALETTE["grid"], zorder=0)
    ax_a.set_axisbelow(True)

    ax_a.bar(xs, rates, width=0.46, color=bar_colors, edgecolor="none", zorder=3)
    ax_a.errorbar(
        xs, rates, yerr=[yerr_lo, yerr_hi],
        fmt="none", ecolor=PALETTE["ink"], elinewidth=1.4, capsize=5, capthick=1.4, zorder=4,
    )

    counts_txt = [f"{room['backpasses']} of {room['completed']} passes", f"{lim['backpasses']} of {lim['completed']} passes"]
    for x, r_val, hi, c_txt, col in zip(xs, rates, yerr_hi, counts_txt, bar_colors):
        ax_a.text(
            x, r_val + hi + 2.9, f"{r_val:.1f}%",
            ha="center", va="bottom", fontsize=15.5, fontweight="bold", color=col,
        )
        ax_a.text(
            x, r_val + hi + 0.75, c_txt,
            ha="center", va="bottom", fontsize=9.0, color=PALETTE["muted"],
        )

    ax_a.annotate(
        f"{mp['relative_risk']:.1f}× more backpasses\n(same SkillCorner label)",
        xy=(0.75, 28.5), xytext=(-0.05, 29.8),
        ha="left", va="center", fontsize=9.4, fontweight="bold", color="#7C5308",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=PALETTE["gold_bg"], edgecolor=PALETTE["gold"], linewidth=1.2),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["gold"], lw=1.6, connectionstyle="arc3,rad=-0.18"),
        zorder=5,
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(
        ["Room to carry\n+ open forward pass", "Little room to carry\n+ forward lanes blocked"],
        fontsize=9.8, fontweight="bold", color=PALETTE["ink"],
    )
    ax_a.tick_params(axis="x", length=0, pad=8)
    ax_a.set_ylabel("Completed passes played backwards (%)", fontsize=9.8, color=PALETTE["ink"], fontweight="bold")
    ax_a.set_ylim(0, 44)
    ax_a.set_xlim(-0.48, 1.48)
    ax_a.set_yticks([0, 10, 20, 30, 40])
    ax_a.set_yticklabels(["0%", "10%", "20%", "30%", "40%"], fontsize=9.2, color=PALETTE["muted"])
    ax_a.set_title(
        "Backpass rate under SkillCorner \"Medium Pressure\"",
        loc="left", fontsize=11.1, fontweight="bold", color=PALETTE["ink"], pad=16,
    )

    # =========================================================================
    # Right half: Credit breakdown for the exact 151 tight-press plays
    # =========================================================================
    ax_b = fig.add_axes([0.520, 0.165, 0.425, 0.560], zorder=2)
    ax_b.set_facecolor("none")
    for spine in ("top", "right", "left", "bottom"):
        ax_b.spines[spine].set_visible(False)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 10)

    ax_b.set_title(
        f"Who closed those {lim['completed']} tight presses?",
        loc="left", fontsize=11.4, fontweight="bold", color=PALETTE["ink"], pad=14,
    )
    ax_b.text(
        0.5, 9.25,
        "Average Shapley share of closed carries on the \"Little room to carry\" plays",
        fontsize=9.3, color=PALETTE["muted"], va="top",
    )

    segs = [
        ("Leading defender", 100.0 * cr["phi_1st"], PALETTE["lead"]),
        ("Supporting defenders", 100.0 * cr["phi_support"], PALETTE["support"]),
        ("Touchline", 100.0 * cr["phi_bnd"], PALETTE["boundary"]),
    ]

    bar_x0, bar_w_total = 0.5, 99.0
    bar_y, bar_h = 5.65, 2.05
    left = bar_x0
    for label, pct, col in segs:
        seg_w = bar_w_total * (pct / 100.0)
        rect = patches.FancyBboxPatch(
            (left + 0.35, bar_y), seg_w - 0.7, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.22",
            facecolor=col, edgecolor="none", zorder=3,
        )
        ax_b.add_patch(rect)
        ax_b.text(
            left + seg_w / 2.0, bar_y + bar_h / 2.0,
            f"{pct:.0f}%",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color="#FFFFFF", zorder=4,
        )
        left += seg_w

    # Gold bracket joining Supporting defenders + Touchline
    b_start = bar_x0 + bar_w_total * cr["phi_1st"] + 0.5
    b_end = bar_x0 + bar_w_total - 0.5
    b_mid = 0.5 * (b_start + b_end)
    by_top, by_bot = bar_y - 0.35, bar_y - 0.85
    ax_b.plot(
        [b_start, b_start, b_end, b_end],
        [by_top, by_bot, by_bot, by_top],
        color=PALETTE["gold"], lw=2.0, solid_capstyle="round", zorder=4,
    )
    ax_b.text(
        min(b_mid, 81.5), by_bot - 0.38,
        f"{100.0 * cr['support_plus_touchline']:.1f}% (~one-third)\nbeyond the leading presser",
        ha="center", va="top", fontsize=9.6, fontweight="bold", color="#7C5308",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["gold_bg"], edgecolor=PALETTE["gold"], linewidth=1.1),
    )

    # Clean 3-column legend at bottom of right half
    leg_y = 0.95
    col_xs = [0.5, 35.0, 72.0]
    sub_notes = ["Closest presser", "2nd+ defenders", "Out of play"]
    for (label, pct, col), lx, note in zip(segs, col_xs, sub_notes):
        ax_b.add_patch(
            patches.FancyBboxPatch(
                (lx, leg_y + 0.30), 2.6, 0.74,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=col, edgecolor="none",
            )
        )
        ax_b.text(lx + 3.8, leg_y + 0.80, f"{label}", fontsize=9.4, fontweight="bold", color=PALETTE["ink"], va="center")
        ax_b.text(lx + 3.8, leg_y + 0.08, f"{pct:.1f}% · {note}", fontsize=8.4, color=PALETTE["muted"], va="center")

    # Clean, readable single-line footer
    fig.text(
        0.036, 0.045,
        "Pure physics, zero machine learning · Strictly causal velocities · Error bars show 95% Wilson confidence intervals",
        fontsize=9.6, color=PALETTE["muted"],
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=PALETTE["paper"])
    plt.close(fig)
    print(f"Saved Figure 2 -> {out_path}")


def main() -> None:
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_figure_1(fig_dir / "fig1_presscone.png")
    make_figure_2(fig_dir / "fig2_validation.png")


if __name__ == "__main__":
    main()
