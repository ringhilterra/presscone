"""Generate the two publication-grade submission figures for PressCone.

Outputs:
  - presscone/figures/fig1_mechanism.png  (Hero: Match 2006229, 6:13, M. Tilio trap)
  - presscone/figures/fig2_results.png    (15-Match Locked Holdout Proof + Shapley + FOV)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from presscone import PressConeConfig, press_cone
from presscone.data import DEV_MATCH_IDS, extract_possession_snapshots, load_match, resolve_cup_dir
from presscone.viz import COLORS, plot_presscone_hero

FROZEN_CFG = PressConeConfig(
    horizon_s=1.2,
    capture_radius_m=1.2,
    reaction_delay_s=0.2,
    def_accel_mps2=4.0,
    def_vmax_mps=8.5,
    carrier_vmax_mps=6.5,
    carrier_accel_mps2=4.5,
    carrier_steer_horizon_s=0.8,
    pass_speed_mps=15.0,
    n_time_steps=16,
    grid_step_mps=0.35,
    include_boundary=True,
)


def make_figure_1(out_path: Path) -> None:
    mid, eid = 2006229, "8_66"
    m = load_match(mid)
    cup_root = resolve_cup_dir()
    meta = json.loads((cup_root / "matches" / str(mid) / f"{mid}_match.json").read_text())
    pmap = {int(p["id"]): p.get("short_name", str(p["id"])) for p in meta["players"]}
    ev = pd.read_csv(cup_root / "matches" / str(mid) / f"{mid}_dynamic_events.csv", low_memory=False)
    r = ev[ev["event_id"] == eid].iloc[0]

    # Lookup passing-option receiver names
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
    pass_labels = []
    for k in range(len(s["passes_xy"])):
        nm = po_names[k] if k < len(po_names) else f"P{k+1}"
        tag = " (blocked)" if res.pass_blocked_mask[k] else " (open)"
        pass_labels.append(nm + tag)

    subtitle = (
        f"Melbourne City vs. Macarthur FC (Held-Out Match {mid}, {int(r['minute_start'])}:{int(r['second_start']):02d})  ·  "
        f"Carrier: {r['player_name']} ({r['player_position']})  ·  Nearest defender: {s['d_min']:.1f} m away"
    )
    outcome_note = "Observed outcome:\nBackward pass to\nN. Atkinson"

    fig = plot_presscone_hero(
        carrier_xy=s["carrier_xy"],
        carrier_v=s["carrier_v"],
        def_xy=s["def_xy"],
        def_v=s["def_v"],
        def_det=s["def_det"],
        def_labels=def_labels,
        res=res,
        cfg=cfg,
        passes_xy=s["passes_xy"],
        pass_labels=pass_labels,
        carrier_name=str(r["player_name"]),
        match_subtitle=subtitle,
        outcome_note=outcome_note,
        save_path=str(out_path),
    )
    plt.close(fig)
    print(f"Saved Figure 1 -> {out_path}")


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def make_figure_2(out_path: Path) -> None:
    res = json.loads(Path("outputs/holdout_results.json").read_text())
    df = pd.read_parquet("outputs/scored_20m.parquet")
    hold = df[~df["match_id"].isin(DEV_MATCH_IDS)].copy()

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
        }
    )

    fig = plt.figure(figsize=(16.2, 5.6), dpi=220, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # ==================== PANEL A: ZERO-ML DOSE-RESPONSE CURVE ====================
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
    x_pos = np.arange(len(labels))

    for tgt, lbl, col, mk in [
        ("no_prog_escape_4s", "No 4 s progressive escape", "#0D9488", "s"),
        ("forced_bwd_or_loss", "Forced backward or turnover", "#2563EB", "^"),
        ("forced_bwd_pass", "Forced backward pass (completed)", "#E63946", "o"),
    ]:
        sub = hold[hold[tgt].isin([0, 1])].copy()
        sub["bin"] = pd.cut(sub["pc_total"], bins=bins, labels=labels, include_lowest=True)
        ys, lo, hi = [], [], []
        for b in labels:
            g = sub[sub["bin"] == b]
            n = len(g)
            k = float(g[tgt].sum())
            p = k / n
            c_lo, c_hi = wilson_ci(k, n)
            ys.append(p * 100.0)
            lo.append((p - c_lo) * 100.0)
            hi.append((c_hi - p) * 100.0)
        ax1.errorbar(
            x_pos, ys, yerr=[lo, hi], color=col, marker=mk, markersize=6.8,
            lw=2.3, capsize=3.5, label=lbl, zorder=4
        )
        # Annotate endpoints cleanly above error caps
        ax1.text(0, ys[0] + hi[0] + 2.4, f"{ys[0]:.0f}%", fontsize=8.3, fontweight="bold", color=col, ha="center")
        ax1.text(len(labels) - 1, ys[-1] + hi[-1] + 2.4, f"{ys[-1]:.0f}%", fontsize=8.3, fontweight="bold", color=col, ha="center")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 99)
    ax1.set_xlabel("PressCone Carry Closure (Zero-ML Physics)", fontsize=9.2, color=COLORS["text_muted"])
    ax1.set_ylabel("Observed Outcome Rate (%)", fontsize=9.2, color=COLORS["text_muted"])
    ax1.set_title("A. Higher Closure → Fewer Escapes\n(15 Held-Out Matches, Zero ML)", fontsize=10.8, fontweight="bold", color=COLORS["text_dark"], pad=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # ==================== PANEL B: HELD-OUT BASELINE BENCHMARK + FOV BADGE ====================
    fbp = res["targets_holdout"]["forced_bwd_pass"]
    uni = fbp["univariate"]
    bar_items = [
        ("Placebo\n(circular shift)", uni["pl_inb"]["auc"], uni["pl_inb"]["ci_low"], uni["pl_inb"]["ci_high"], "#94A3B8"),
        ("Static 1.3m Disks\n(v=0, a=0)", uni["st_total"]["auc"], uni["st_total"]["ci_low"], uni["st_total"]["ci_high"], "#64748B"),
        ("SkillCorner\nPressure Flag", uni["sk_pressure"]["auc"], uni["sk_pressure"]["ci_low"], uni["sk_pressure"]["ci_high"], "#475569"),
        ("Nearest Defender\nDistance (-d_min)", uni["neg_d_min"]["auc"], uni["neg_d_min"]["ci_low"], uni["neg_d_min"]["ci_high"], "#2563EB"),
        ("PressCone\n(Zero-ML Dynamic)", uni["pc_total"]["auc"], uni["pc_total"]["ci_low"], uni["pc_total"]["ci_high"], "#E63946"),
    ]
    y2 = np.arange(len(bar_items))
    vals = [b[1] for b in bar_items]
    err_lo = [b[1] - b[2] for b in bar_items]
    err_hi = [b[3] - b[1] for b in bar_items]
    bcols = [b[4] for b in bar_items]

    ax2.barh(y2, vals, xerr=[err_lo, err_hi], height=0.58, color=bcols, edgecolor="white", capsize=3, error_kw=dict(ecolor="#0F172A", lw=1.1), zorder=3)
    ax2.axvline(0.50, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    for yi, v, hi in zip(y2, vals, err_hi):
        ax2.text(v + hi + 0.008, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color=COLORS["text_dark"])

    ax2.set_yticks(y2)
    ax2.set_yticklabels([b[0] for b in bar_items], fontsize=8.5, fontweight="bold", color=COLORS["text_dark"])
    ax2.set_xlim(0.42, 0.745)
    ax2.set_xlabel("Held-Out AUROC (95% Match-Clustered CI)", fontsize=9.2, color=COLORS["text_muted"])
    ax2.set_title("B. Zero-ML Forced Backward Pass\nvs. Static, Distance & Pressure Baselines", fontsize=10.8, fontweight="bold", color=COLORS["text_dark"], pad=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.8)

    # Compact verified lift & FOV immunity callout box
    fov_seen = res["fov_holdout"]["seen_active_total"] * 100.0
    fov_10 = res["fov_holdout"]["all10_outfield_detected"] * 100.0
    sk_lift = fbp["pairs"]["sk_po_pc_vs_sk_po"]["lomo"]["delta"]
    sk_wins = fbp["pairs"]["sk_po_pc_vs_sk_po"]["lomo_wins_15"]
    sup_lift = res["support_incremental_holdout"]["turnover_4s"]["delta"]
    sup_wins = res["support_incremental_holdout"]["turnover_4s"]["wins_15"]

    callout = (
        f"Held-out context lifts:  +PressCone over SkillCorner +{sk_lift:.3f} ({sk_wins}/15)  ·  "
        f"+Support+Touchline on 4s regain +{sup_lift:.3f} ({sup_wins}/15)  ·  "
        f"Broadcast FOV clean: {fov_seen:.1f}% vs {fov_10:.1f}% (all-10)"
    )
    fig.text(
        0.5, 0.015, callout, ha="center", va="bottom",
        fontsize=8.6, fontweight="bold", color=COLORS["text_dark"],
        bbox=dict(boxstyle="round,pad=0.4", fc="#F8FAFC", ec="#94A3B8", lw=0.9),
    )

    # ==================== PANEL C: SHAPLEY SHARE BY ZONE & TRAP TYPE ====================
    sh = res["shapley_holdout"]
    groups = [
        ("Wide Zone\n(|y| ≥ 24 m)", sh["wide_zone"]),
        ("Multi-Defender\n(≥2 active)", sh["multi_defender"]),
        ("Half-Space\n(14–24 m)", sh["half_space"]),
        ("Central Zone\n(|y| < 14 m)", sh["central_zone"]),
    ]
    y3 = np.arange(len(groups))[::-1]
    s1 = np.array([g[1]["first"] * 100 for g in groups])
    s2 = np.array([g[1]["second"] * 100 for g in groups])
    s3 = np.array([g[1]["third_plus"] * 100 for g in groups])
    sb = np.array([g[1]["touchline"] * 100 for g in groups])

    ax3.barh(y3, s1, height=0.56, color=COLORS["def1"], label="1st Presser", edgecolor="white", lw=0.8)
    ax3.barh(y3, s2, left=s1, height=0.56, color=COLORS["def2"], label="2nd Support", edgecolor="white", lw=0.8)
    ax3.barh(y3, s3, left=s1 + s2, height=0.56, color=COLORS["def3"], label="3rd+ Support", edgecolor="white", lw=0.8)
    ax3.barh(y3, sb, left=s1 + s2 + s3, height=0.56, color=COLORS["boundary"], label="Touchline (11th)", edgecolor="white", lw=0.8)

    for yi, v1, v2, v3, vb in zip(y3, s1, s2, s3, sb):
        ax3.text(v1 / 2, yi, f"{v1:.0f}%", va="center", ha="center", fontsize=8.5, fontweight="bold", color="white")
        if v2 >= 8.0:
            ax3.text(v1 + v2 / 2, yi, f"{v2:.0f}%", va="center", ha="center", fontsize=8.2, fontweight="bold", color="white")
        if vb >= 10.0:
            ax3.text(v1 + v2 + v3 + vb / 2, yi, f"{vb:.0f}%", va="center", ha="center", fontsize=8.5, fontweight="bold", color="white")

    ax3.set_yticks(y3)
    ax3.set_yticklabels([g[0] for g in groups], fontsize=8.8, fontweight="bold", color=COLORS["text_dark"])
    ax3.set_xlim(0, 100)
    ax3.set_xlabel("Share of Total PressCone Closure (%)", fontsize=9.2, color=COLORS["text_muted"])
    ax3.set_title("C. Who Actually Closes the Trap?\nExact Shapley Split Across 15 Matches", fontsize=10.8, fontweight="bold", color=COLORS["text_dark"], pad=9)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle(
        "Locked 15-Match Held-Out Evaluation (n = 10,977 Open-Play Possessions, DEV-Frozen Physics)",
        fontsize=13.0, fontweight="bold", color=COLORS["text_dark"], y=0.98
    )
    plt.subplots_adjust(left=0.05, right=0.98, top=0.83, bottom=0.24)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Figure 2 -> {out_path}")


if __name__ == "__main__":
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_figure_1(fig_dir / "fig1_mechanism.png")
    make_figure_2(fig_dir / "fig2_results.png")
