"""Publication-grade visualizations for PressCone (Pitch + Escape Dial + Exact Shapley)."""

from __future__ import annotations

from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .core import PressConeConfig, PressConeResult, _compute_vo_coverage, make_velocity_grid

# Editorial palette matched to the PressCone video and validation figures
COLORS = {
    "paper": "#F8F7F3",
    "pitch_bg": "#F4F7F4",
    "pitch_line": "#CBD5E1",
    "touchline": "#334155",
    "carrier": "#F59E0B",
    "carrier_edge": "#78350F",
    "open": "#2FA87E",      # Open escape routes
    "def1": "#E86853",      # 1st contributor (coral)
    "def2": "#2E93C9",      # 2nd contributor (blue)
    "def3": "#3B82F6",      # 3rd contributor
    "def_other": "#94A3B8",
    "boundary": "#64748B",  # Touchline ("11th defender")
    "overlap": "#8B68CC",   # Shared coverage (m(u) >= 2)
    "pass_open": "#2FA87E",
    "pass_blocked": "#D94F3D",
    "att_team": "#FDE68A",
    "text_dark": "#1E242B",
    "text_muted": "#5A6570",
}


def compute_dial_cells(
    carrier_xy: np.ndarray,
    carrier_v: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    cfg: PressConeConfig,
    fine_step: float = 0.14,
) -> dict:
    """Compute high-resolution velocity-space grid cells for plotting the escape dial."""
    u_base = make_velocity_grid(cfg.carrier_vmax_mps, fine_step)
    if cfg.carrier_accel_mps2 is not None:
        max_dv = cfg.carrier_accel_mps2 * cfg.carrier_steer_horizon_s
        dv2 = (u_base[:, 0] - carrier_v[0]) ** 2 + (u_base[:, 1] - carrier_v[1]) ** 2
        u_grid = u_base[dv2 <= (max_dv * max_dv + 1e-9)]
        if len(u_grid) < 10:
            u_grid = u_base
    else:
        u_grid = u_base

    t_steps = np.linspace(
        cfg.horizon_s / cfg.n_time_steps, cfg.horizon_s, cfg.n_time_steps, dtype=np.float64
    )
    def_cov = _compute_vo_coverage(
        carrier_xy,
        u_grid,
        def_xy,
        def_v,
        t_steps,
        r0=cfg.capture_radius_m,
        tau=cfg.reaction_delay_s,
        a_max=cfg.def_accel_mps2,
        v_max=cfg.def_vmax_mps,
    )
    end_x = carrier_xy[0] + u_grid[:, 0] * cfg.horizon_s
    end_y = carrier_xy[1] + u_grid[:, 1] * cfg.horizon_s
    bnd_cov = (np.abs(end_x) > 0.5 * cfg.pitch_length) | (np.abs(end_y) > 0.5 * cfg.pitch_width)
    return {"u_grid": u_grid, "def_cov": def_cov, "bnd_cov": bnd_cov}


def plot_presscone_hero(
    carrier_xy: np.ndarray,
    carrier_v: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    def_det: np.ndarray,
    def_labels: list[str],
    res: PressConeResult,
    cfg: PressConeConfig,
    passes_xy: Optional[np.ndarray] = None,
    pass_labels: Optional[list[str]] = None,
    carrier_name: str = "Ball Carrier",
    match_subtitle: str = "",
    outcome_note: str = "",
    save_path: Optional[str] = None,
    dpi: int = 220,
) -> plt.Figure:
    """Render Figure 1: unified 3-view PressCone breakdown (Pitch | Escape Dial | Exact Shapley)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica Neue"],
            "axes.edgecolor": "#D8DDD8",
        }
    )

    fig = plt.figure(figsize=(16.2, 6.2), dpi=dpi, facecolor=COLORS["paper"])
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.08, 0.94], wspace=0.34)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_s = fig.add_subplot(gs[0, 2])
    ax_s.set_facecolor(COLORS["paper"])

    # Rank defenders by exact Shapley credit
    order = np.argsort(-res.shapley_defenders)
    rank_of = {int(idx): r for r, idx in enumerate(order)}
    def_color_map = {}
    for i in range(len(def_xy)):
        r = rank_of[i]
        if res.shapley_defenders[i] > 0.01:
            if r == 0:
                def_color_map[i] = COLORS["def1"]
            elif r == 1:
                def_color_map[i] = COLORS["def2"]
            elif r == 2:
                def_color_map[i] = COLORS["def3"]
            else:
                def_color_map[i] = "#6366F1"
        else:
            def_color_map[i] = COLORS["def_other"]

    # ==================== PANEL A: PITCH SNAPSHOT ====================
    ax_p.set_facecolor(COLORS["pitch_bg"])
    half_l = 0.5 * cfg.pitch_length
    half_w = 0.5 * cfg.pitch_width

    # Pitch markings
    ax_p.plot([-half_l, half_l], [half_w, half_w], color=COLORS["touchline"], lw=3.0, zorder=2)
    ax_p.plot([-half_l, half_l], [-half_w, -half_w], color=COLORS["touchline"], lw=3.0, zorder=2)
    ax_p.plot([half_l, half_l], [-half_w, half_w], color=COLORS["touchline"], lw=3.0, zorder=2)
    ax_p.plot([-half_l, -half_l], [-half_w, half_w], color=COLORS["touchline"], lw=3.0, zorder=2)
    ax_p.plot([0, 0], [-half_w, half_w], color=COLORS["pitch_line"], lw=1.2, zorder=1)
    # Penalty box (+x attacking end & -x defending end)
    for sx in (1.0, -1.0):
        bx = sx * (half_l - 16.5)
        ax_p.plot([bx, sx * half_l], [20.16, 20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)
        ax_p.plot([bx, sx * half_l], [-20.16, -20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)
        ax_p.plot([bx, bx], [-20.16, 20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)

    # Shade out-of-bounds strip subtly
    ax_p.axhspan(half_w, half_w + 10, color="#E2E8F0", alpha=0.85, zorder=0)
    ax_p.axhspan(-half_w - 10, -half_w, color="#E2E8F0", alpha=0.85, zorder=0)
    ax_p.axvspan(half_l, half_l + 10, color="#E2E8F0", alpha=0.85, zorder=0)

    # Pass rays
    if passes_xy is not None and len(passes_xy) > 0:
        for k in range(len(passes_xy)):
            blocked = bool(res.pass_blocked_mask[k]) if k < len(res.pass_blocked_mask) else False
            col = COLORS["pass_blocked"] if blocked else COLORS["pass_open"]
            ls = "--" if blocked else "-"
            ax_p.plot(
                [carrier_xy[0], passes_xy[k, 0]],
                [carrier_xy[1], passes_xy[k, 1]],
                color=col,
                ls=ls,
                lw=1.8,
                alpha=0.85,
                zorder=3,
            )
            ax_p.scatter(
                passes_xy[k, 0],
                passes_xy[k, 1],
                s=75,
                facecolor=COLORS["att_team"],
                edgecolor=col,
                linewidth=1.8,
                zorder=5,
            )
            if pass_labels and k < len(pass_labels):
                # Keep pass labels well clear of pass arrows and touchline.
                is_behind = passes_xy[k, 0] < carrier_xy[0] - 1.0
                toward_left = passes_xy[k, 0] > carrier_xy[0] + 10
                if is_behind:
                    dx_p, dy_p, ha_p = 0, -14, "center"
                elif toward_left:
                    dx_p, dy_p, ha_p = -6, 6 if passes_xy[k, 1] > carrier_xy[1] else -12, "right"
                else:
                    dx_p, dy_p, ha_p = 6, -4, "left"
                ax_p.annotate(
                    pass_labels[k],
                    (passes_xy[k, 0], passes_xy[k, 1]),
                    xytext=(dx_p, dy_p),
                    ha=ha_p,
                    bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0),
                    textcoords="offset points",
                    fontsize=7.8,
                    color=col,
                    fontweight="bold",
                    zorder=7,
                )

    # Carrier 1.2s reach circle (subtle dashed)
    reach_c = patches.Circle(
        (carrier_xy[0] + carrier_v[0] * 0.5, carrier_xy[1] + carrier_v[1] * 0.5),
        radius=cfg.carrier_vmax_mps * cfg.horizon_s * 0.55,
        facecolor="none",
        edgecolor=COLORS["carrier"],
        ls=":",
        lw=1.2,
        alpha=0.6,
        zorder=2,
    )
    ax_p.add_patch(reach_c)

    # Defenders + velocity vectors (shared defending-team fill + colored outer ring matching the dial)
    for i in range(len(def_xy)):
        col = def_color_map[i]
        is_act = res.shapley_defenders[i] > 0.01
        ls_edge = "-" if def_det[i] else "--"
        if is_act:
            # Outer colored ring matching dial & Shapley bar
            ax_p.scatter(
                def_xy[i, 0],
                def_xy[i, 1],
                s=225,
                facecolor="none",
                edgecolor=col,
                linewidth=3.0,
                linestyle=ls_edge,
                zorder=6,
            )
            # Shared dark defending-team fill inside
            ax_p.scatter(
                def_xy[i, 0],
                def_xy[i, 1],
                s=115,
                facecolor="#1E293B",
                edgecolor="white",
                linewidth=1.0,
                zorder=7,
            )
        else:
            ax_p.scatter(
                def_xy[i, 0],
                def_xy[i, 1],
                s=75,
                facecolor="#64748B",
                edgecolor="white" if def_det[i] else "#1E293B",
                linewidth=1.0,
                linestyle=ls_edge,
                alpha=0.55,
                zorder=4,
            )
        # Velocity arrow (scaled by 0.8s)
        spd = float(np.hypot(def_v[i, 0], def_v[i, 1]))
        if is_act and spd > 0.4:
            ax_p.annotate(
                "",
                xy=(def_xy[i, 0] + def_v[i, 0] * 0.8, def_xy[i, 1] + def_v[i, 1] * 0.8),
                xytext=(def_xy[i, 0], def_xy[i, 1]),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0 if is_act else 1.1, mutation_scale=11),
                zorder=5,
            )
        if is_act:
            r = rank_of[i] + 1
            lbl = f"D{r}: {def_labels[i]}" if i < len(def_labels) else f"D{r}"
            # Offset label cleanly away from carrier
            dx_off = 7 if def_xy[i, 0] >= carrier_xy[0] else -7
            dy_off = 8 if def_xy[i, 1] >= carrier_xy[1] else -14
            ax_p.annotate(
                lbl,
                (def_xy[i, 0], def_xy[i, 1]),
                xytext=(dx_off, dy_off),
                ha="left" if dx_off > 0 else "right",
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.88, lw=0.8),
                zorder=8,
            )

    # Ball carrier + velocity arrow
    ax_p.scatter(
        carrier_xy[0],
        carrier_xy[1],
        s=185,
        facecolor=COLORS["carrier"],
        edgecolor=COLORS["carrier_edge"],
        linewidth=2.2,
        zorder=9,
    )
    if np.hypot(carrier_v[0], carrier_v[1]) > 0.3:
        ax_p.annotate(
            "",
            xy=(carrier_xy[0] + carrier_v[0] * 0.8, carrier_xy[1] + carrier_v[1] * 0.8),
            xytext=(carrier_xy[0], carrier_xy[1]),
            arrowprops=dict(arrowstyle="-|>", color=COLORS["carrier_edge"], lw=2.4, mutation_scale=13),
            zorder=8,
        )
    ax_p.annotate(
        carrier_name,
        (carrier_xy[0], carrier_xy[1]),
        xytext=(-14, -19),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["carrier_edge"],
        bbox=dict(boxstyle="round,pad=0.2", fc="#FEF3C7", ec=COLORS["carrier_edge"], lw=0.9),
        zorder=10,
    )

    # Smart zoomed window around carrier & active defenders
    win_x = 17.5
    win_y = 14.5
    if passes_xy is not None and len(passes_xy):
        # Keep pass receivers in the crop, including long diagonals.
        span = np.max(np.abs(passes_xy - carrier_xy), axis=0)
        win_x = max(win_x, span[0] + 2)
        if abs(carrier_xy[1]) <= half_w - 11:
            win_y = max(win_y, span[1] + 2)
        else:
            inward = half_w - np.sign(carrier_xy[1]) * passes_xy[:, 1]
            win_y = max(win_y, (inward.max() + 5.2) / 2)
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])
    ymin = cy - win_y
    ymax = cy + win_y
    if cy > half_w - 11.0:
        ymax = half_w + 3.2
        ymin = ymax - 2 * win_y
    elif cy < -half_w + 11.0:
        ymin = -half_w - 3.2
        ymax = ymin + 2 * win_y
    ax_p.set_xlim(cx - win_x, cx + win_x)
    ax_p.set_ylim(ymin, ymax)
    ax_p.set_aspect("equal")

    # Label touchline as 11th defender if visible (placed well clear of carrier badge)
    tx_lbl = cx + 11.2 if cx + 11.2 < cx + win_x - 2.0 else cx - 11.2
    if ymax >= half_w - 0.5:
        ax_p.text(
            tx_lbl, half_w + 1.0, "TOUCHLINE (11th)",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=COLORS["touchline"]
        )
    elif ymin <= -half_w + 0.5:
        ax_p.text(
            tx_lbl, -half_w - 1.0, "TOUCHLINE (11th)",
            ha="center", va="top", fontsize=8.4, fontweight="bold", color=COLORS["touchline"]
        )

    ax_p.set_xlabel("Attacking direction (+x, m)  →", fontsize=9, color=COLORS["text_muted"])
    ax_p.set_ylabel("Pitch width (y, m)", fontsize=9, color=COLORS["text_muted"])
    ax_p.set_title("Match freeze-frame  ·  Attack →", fontsize=11, fontweight="bold", color=COLORS["text_dark"], pad=10)
    if outcome_note:
        ax_p.text(
            0.03, 0.96, outcome_note, transform=ax_p.transAxes,
            ha="left", va="top",
            fontsize=8.3, fontweight="bold", color=COLORS["text_dark"],
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#94A3B8", alpha=0.94),
            zorder=11,
        )

    # ==================== PANEL B: VELOCITY-SPACE ESCAPE DIAL ====================
    dial = compute_dial_cells(carrier_xy, carrier_v, def_xy, def_v, cfg, fine_step=cfg.grid_step_mps)
    u = dial["u_grid"]
    def_cov = dial["def_cov"]
    bnd_cov = dial["bnd_cov"]

    full_cov = np.vstack([def_cov, bnd_cov[None, :]]) if cfg.include_boundary else def_cov
    mult = full_cov.sum(axis=0)

    # Outer max-speed ring
    ax_d.set_facecolor("#F8FAFC")
    ring_max = patches.Circle((0, 0), cfg.carrier_vmax_mps, fc="#F1F5F9", ec="#94A3B8", lw=1.2, ls="--", zorder=0)
    ax_d.add_patch(ring_max)
    # Crosshairs
    ax_d.axhline(0, color="#CBD5E1", lw=0.9, zorder=1)
    ax_d.axvline(0, color="#CBD5E1", lw=0.9, zorder=1)

    # Plot velocity cells by ownership
    cell_s = 58 * (cfg.grid_step_mps / 0.35) ** 2
    open_m = mult == 0
    if open_m.any():
        ax_d.scatter(u[open_m, 0], u[open_m, 1], s=cell_s, c=COLORS["open"], alpha=0.88, marker="s", linewidths=0, zorder=2, label="Open escape")

    # Unique boundary
    uniq_bnd_m = (mult == 1) & bnd_cov
    if uniq_bnd_m.any():
        ax_d.scatter(u[uniq_bnd_m, 0], u[uniq_bnd_m, 1], s=cell_s, c=COLORS["boundary"], alpha=0.72, marker="s", linewidths=0, zorder=2)

    # Unique per defender
    for i in range(len(def_xy)):
        um = (mult == 1) & def_cov[i]
        if um.any():
            ax_d.scatter(u[um, 0], u[um, 1], s=cell_s, c=def_color_map[i], alpha=0.80, marker="s", linewidths=0, zorder=3)

    # Shared overlap (m(u) >= 2)
    ov_m = mult >= 2
    if ov_m.any():
        ax_d.scatter(u[ov_m, 0], u[ov_m, 1], s=cell_s, c=COLORS["overlap"], alpha=0.78, marker="s", linewidths=0, zorder=4)

    # Carrier current velocity marker
    ax_d.scatter(
        carrier_v[0], carrier_v[1], s=110, facecolor=COLORS["carrier"],
        edgecolor=COLORS["carrier_edge"], linewidth=1.8, zorder=7
    )
    ax_d.annotate(
        "Carrier velocity", (carrier_v[0], carrier_v[1]),
        xytext=(7, -14), textcoords="offset points", fontsize=7.8, fontweight="bold",
        color=COLORS["carrier_edge"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec=COLORS["carrier_edge"], lw=0.7),
        zorder=8,
    )

    # Pass-ray directional markers on outer ring
    if passes_xy is not None and len(passes_xy) > 0:
        r_ring = cfg.carrier_vmax_mps + 0.55
        for k in range(len(passes_xy)):
            vec = passes_xy[k] - carrier_xy
            norm = max(float(np.hypot(vec[0], vec[1])), 1e-6)
            ux_p, uy_p = (vec[0] / norm) * r_ring, (vec[1] / norm) * r_ring
            blocked = bool(res.pass_blocked_mask[k]) if k < len(res.pass_blocked_mask) else False
            col = COLORS["pass_blocked"] if blocked else COLORS["pass_open"]
            mk = "X" if blocked else "^"
            ax_d.scatter(ux_p, uy_p, s=95, c=col, marker=mk, edgecolor="white", lw=0.8, zorder=9)
    lim = cfg.carrier_vmax_mps + 1.9
    ax_d.set_xlim(-lim, lim)
    ax_d.set_ylim(-lim, lim)
    ax_d.set_aspect("equal")
    ax_d.text(lim - 0.25, 0.25, "Forward →", ha="right", va="bottom", fontsize=8, fontweight="bold", color=COLORS["text_muted"])
    ax_d.text(-lim + 0.25, 0.25, "← Backward", ha="left", va="bottom", fontsize=8, color=COLORS["text_muted"])
    ax_d.text(
        -lim + 0.3, lim - 0.25, "Purple = shared  ·  Green = open\n× Blocked pass   △ Open pass",
        ha="left", va="top", fontsize=7.4, color=COLORS["text_muted"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D8DDD8", alpha=0.92),
        zorder=9,
    )
    ax_d.set_xlabel("Forward carry speed (m/s)", fontsize=9, color=COLORS["text_muted"])
    ax_d.set_ylabel("Lateral carry speed (m/s)", fontsize=9, color=COLORS["text_muted"])
    ax_d.set_title(f"Carrier escape dial  ·  {cfg.horizon_s:.1f} s horizon", fontsize=11, fontweight="bold", color=COLORS["text_dark"], pad=10)

    # Dial status badge
    open_pct = 100.0 * (1.0 - res.carry_closure_total)
    fwd_pct = 100.0 * res.carry_closure_forward
    ax_d.text(
        0.5, 0.03,
        f"Total Closed: {100*res.carry_closure_total:.0f}%  |  Forward Closed: {fwd_pct:.0f}%  |  Open: {open_pct:.0f}%",
        transform=ax_d.transAxes, ha="center", va="bottom", fontsize=8.3, fontweight="bold",
        color=COLORS["text_dark"],
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#94A3B8", alpha=0.94),
        zorder=10,
    )

    # ==================== PANEL C: EXACT SHAPLEY CREDIT ====================
    items = []
    for rank_i, idx in enumerate(order):
        if res.shapley_defenders[idx] > 0.01:
            lbl = f"D{rank_i+1}: {def_labels[idx]}" if idx < len(def_labels) else f"D{rank_i+1}"
            items.append((lbl, float(res.unique_defenders[idx]), float(res.shared_defenders[idx]), def_color_map[idx]))
    if res.shapley_boundary > 0.005:
        items.append(("Touchline (11th)", float(res.unique_boundary), float(res.shared_boundary), COLORS["boundary"]))
    items.append(("Open Escape", float(1.0 - res.carry_closure_total), 0.0, COLORS["open"]))

    y_pos = np.arange(len(items))[::-1]
    labels_s = [it[0] for it in items]
    uniq_vals = np.array([it[1] * 100.0 for it in items])
    sh_vals = np.array([it[2] * 100.0 for it in items])
    cols_s = [it[3] for it in items]

    ax_s.barh(y_pos, uniq_vals, height=0.58, color=cols_s, edgecolor="white", lw=0.8, label="Closed by them alone")
    ax_s.barh(
        y_pos, sh_vals, left=uniq_vals, height=0.58, color=COLORS["overlap"],
        alpha=0.72, hatch="///", edgecolor="white", lw=0.8, label="Shared overlap (split equally)"
    )

    for yp, u_v, s_v in zip(y_pos, uniq_vals, sh_vals):
        tot_v = u_v + s_v
        txt = f"{tot_v:.1f}%"
        ax_s.text(tot_v + 1.2, yp, txt, va="center", ha="left", fontsize=8.5, fontweight="bold", color=COLORS["text_dark"])

    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels(labels_s, fontsize=9, fontweight="bold", color=COLORS["text_dark"])
    ax_s.set_xlim(0, max(54.0, float((uniq_vals + sh_vals).max()) * 1.25))
    ax_s.set_xlabel("Share of carrier escape dial (%)", fontsize=9, color=COLORS["text_muted"])
    ax_s.set_title("Exact Shapley pressing credit", fontsize=11, fontweight="bold", color=COLORS["text_dark"], pad=10)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax_s.set_axisbelow(True)
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False,
                fontsize=8.5, ncol=2, columnspacing=1, handlelength=1.4)

    # Master title
    fig.suptitle(
        "PressCone: Velocity-Space Escape Dial & Exact Collective Pressing Credit",
        fontsize=13.5, fontweight="bold", color=COLORS["text_dark"], y=0.985
    )
    if match_subtitle:
        fig.text(0.5, 0.928, match_subtitle, ha="center", fontsize=9.5, color=COLORS["text_muted"])

    plt.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.17)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=COLORS["paper"])
    return fig


def plot_tracking_frame(
    carrier_xy: np.ndarray,
    carrier_v: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    def_labels: Optional[list[str]] = None,
    passes_xy: Optional[np.ndarray] = None,
    pass_labels: Optional[list[str]] = None,
    carrier_name: str = "Ball Carrier",
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    title: str = "Raw Tracking Frame (Attacking -> +x)",
    zoom: bool = False,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Render a clean 2D single-frame tracking snapshot before PressCone evaluation."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=180, facecolor="white")
    ax.set_facecolor(COLORS["pitch_bg"])

    half_l = 0.5 * pitch_length
    half_w = 0.5 * pitch_width

    # Pitch markings
    ax.plot([-half_l, half_l], [half_w, half_w], color=COLORS["touchline"], lw=2.4, zorder=2)
    ax.plot([-half_l, half_l], [-half_w, -half_w], color=COLORS["touchline"], lw=2.4, zorder=2)
    ax.plot([half_l, half_l], [-half_w, half_w], color=COLORS["touchline"], lw=2.4, zorder=2)
    ax.plot([-half_l, -half_l], [-half_w, half_w], color=COLORS["touchline"], lw=2.4, zorder=2)
    ax.plot([0, 0], [-half_w, half_w], color=COLORS["pitch_line"], lw=1.2, zorder=1)
    ax.add_patch(
        patches.Circle((0, 0), 9.15, facecolor="none", edgecolor=COLORS["pitch_line"], lw=1.2, zorder=1)
    )
    for sx in (1.0, -1.0):
        bx = sx * (half_l - 16.5)
        ax.plot([bx, sx * half_l], [20.16, 20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)
        ax.plot([bx, sx * half_l], [-20.16, -20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)
        ax.plot([bx, bx], [-20.16, 20.16], color=COLORS["pitch_line"], lw=1.2, zorder=1)

    # Teammates / candidate receivers
    if passes_xy is not None and len(passes_xy) > 0:
        ax.scatter(
            passes_xy[:, 0],
            passes_xy[:, 1],
            s=95,
            facecolor=COLORS["att_team"],
            edgecolor=COLORS["carrier_edge"],
            linewidth=1.4,
            label="Teammates (pass options)",
            zorder=4,
        )
        if pass_labels:
            for k in range(min(len(passes_xy), len(pass_labels))):
                dist_k = float(np.hypot(passes_xy[k, 0] - carrier_xy[0], passes_xy[k, 1] - carrier_xy[1]))
                if dist_k <= 22.0:
                    ax.annotate(
                        pass_labels[k],
                        (passes_xy[k, 0], passes_xy[k, 1]),
                        xytext=(5, -10),
                        textcoords="offset points",
                        fontsize=7.2,
                        color=COLORS["carrier_edge"],
                        zorder=6,
                    )

    # Defenders + velocity vectors
    if len(def_xy) > 0:
        ax.scatter(
            def_xy[:, 0],
            def_xy[:, 1],
            s=105,
            facecolor=COLORS["def1"],
            edgecolor="white",
            linewidth=1.3,
            alpha=0.9,
            label="Defenders",
            zorder=5,
        )
        dists = np.hypot(def_xy[:, 0] - carrier_xy[0], def_xy[:, 1] - carrier_xy[1])
        near_order = np.argsort(dists)
        for i in range(len(def_xy)):
            spd = float(np.hypot(def_v[i, 0], def_v[i, 1]))
            if spd > 0.35:
                ax.annotate(
                    "",
                    xy=(def_xy[i, 0] + def_v[i, 0] * 0.8, def_xy[i, 1] + def_v[i, 1] * 0.8),
                    xytext=(def_xy[i, 0], def_xy[i, 1]),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["def1"], lw=1.5, mutation_scale=10),
                    zorder=5,
                )
        if def_labels:
            for i in near_order[:4]:
                if i < len(def_labels):
                    ax.annotate(
                        f"{def_labels[i]} ({dists[i]:.1f}m)",
                        (def_xy[i, 0], def_xy[i, 1]),
                        xytext=(5, 6),
                        textcoords="offset points",
                        fontsize=7.5,
                        color=COLORS["text_dark"],
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", alpha=0.85, lw=0.7),
                        zorder=7,
                    )

    # Ball carrier + velocity vector
    ax.scatter(
        carrier_xy[0],
        carrier_xy[1],
        s=190,
        facecolor=COLORS["carrier"],
        edgecolor=COLORS["carrier_edge"],
        linewidth=2.2,
        label=f"Carrier ({carrier_name})",
        zorder=8,
    )
    if np.hypot(carrier_v[0], carrier_v[1]) > 0.3:
        ax.annotate(
            "",
            xy=(carrier_xy[0] + carrier_v[0] * 0.8, carrier_xy[1] + carrier_v[1] * 0.8),
            xytext=(carrier_xy[0], carrier_xy[1]),
            arrowprops=dict(arrowstyle="-|>", color=COLORS["carrier_edge"], lw=2.2, mutation_scale=12),
            zorder=8,
        )
    ax.annotate(
        carrier_name,
        (carrier_xy[0], carrier_xy[1]),
        xytext=(6, -15),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["carrier_edge"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF3C7", ec=COLORS["carrier_edge"], lw=0.9),
        zorder=9,
    )

    if zoom:
        ax.set_xlim(max(-half_l - 2, carrier_xy[0] - 20), min(half_l + 2, carrier_xy[0] + 20))
        ax.set_ylim(max(-half_w - 2, carrier_xy[1] - 15), min(half_w + 2, carrier_xy[1] + 15))
    else:
        ax.set_xlim(-half_l - 3, half_l + 3)
        ax.set_ylim(-half_w - 3, half_w + 3)

    ax.set_aspect("equal")
    ax.set_xlabel("x (m) — Attacking Direction →", fontsize=9, color=COLORS["text_muted"])
    ax.set_ylabel("y (m)", fontsize=9, color=COLORS["text_muted"])
    ax.set_title(title, fontsize=11, fontweight="bold", color=COLORS["text_dark"], pad=10)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="white")
    return fig
