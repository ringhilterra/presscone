"""Core PressCone velocity-obstacle engine with exact 1/m(u) Shapley attribution.

Pure NumPy implementation — zero ML dependencies, microseconds per frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class PressConeConfig:
    """Physical and numerical parameters for PressCone."""

    horizon_s: float = 1.2
    capture_radius_m: float = 1.2
    reaction_delay_s: float = 0.2
    def_accel_mps2: float = 4.0
    def_vmax_mps: float = 8.5
    carrier_vmax_mps: float = 6.5
    carrier_accel_mps2: Optional[float] = 4.5  # None = origin-centered disc
    carrier_steer_horizon_s: float = 0.8
    pass_speed_mps: float = 15.0
    n_time_steps: int = 16
    grid_step_mps: float = 0.35
    include_boundary: bool = True
    pitch_length: float = 105.0
    pitch_width: float = 68.0


@dataclass
class PressConeResult:
    """Outputs of a single-frame PressCone evaluation."""

    # Carry velocity-space closure (full feasible set U_carry, with boundary agent if enabled)
    carry_closure_total: float
    carry_closure_defenders_only: float
    carry_closure_inbounds: float  # conditioned on staying in-bounds (no boundary proxy)
    carry_closure_forward: float  # u_x > 0 (progressive toward +x goal), with boundary
    carry_closure_forward_inbounds: float  # u_x > 0 and in-bounds, defenders only
    carry_closure_backward: float  # u_x <= 0, with boundary

    # Exact Shapley attribution for carry closure (sums to carry_closure_total)
    shapley_defenders: np.ndarray  # (N_def,)
    shapley_boundary: float
    unique_defenders: np.ndarray  # (N_def,) exact leave-one-out drop
    unique_boundary: float
    shared_defenders: np.ndarray  # (N_def,)
    shared_boundary: float

    # In-bounds-only defender Shapley (sums to carry_closure_inbounds)
    shapley_inbounds_defenders: np.ndarray  # (N_def,)
    unique_inbounds_defenders: np.ndarray  # (N_def,)

    # Pass-ray closure & Shapley
    n_pass_options: int
    pass_closure_unweighted: float
    pass_closure_xt: float
    pass_shapley_defenders: np.ndarray  # (N_def,)
    pass_unique_defenders: np.ndarray  # (N_def,)
    pass_blocked_mask: np.ndarray  # (K,) bool

    # Diagnostics
    n_grid_total: int
    n_grid_inbounds: int
    n_grid_forward: int
    d_min: float


_GRID_CACHE: dict[Tuple[float, float], np.ndarray] = {}


def make_velocity_grid(vmax: float, step: float) -> np.ndarray:
    """Return symmetric equal-area 2D velocity grid inside ||u|| <= vmax. Shape (G, 2)."""
    key = (round(float(vmax), 4), round(float(step), 4))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    half_n = int(np.floor(vmax / step))
    coords = np.arange(-half_n, half_n + 1, dtype=np.float64) * step
    ux, uy = np.meshgrid(coords, coords, indexing="xy")
    pts = np.stack([ux.ravel(), uy.ravel()], axis=1)
    mask = (pts[:, 0] ** 2 + pts[:, 1] ** 2) <= (vmax * vmax + 1e-9)
    grid = pts[mask]
    _GRID_CACHE[key] = grid
    return grid


def _compute_vo_coverage(
    carrier_xy: np.ndarray,
    u_grid: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    t_steps: np.ndarray,
    r0: float,
    tau: float,
    a_max: float,
    v_max: float,
) -> np.ndarray:
    """Compute boolean coverage matrix (N_def, G) for u_grid in each defender's VO^T.

    A velocity u is covered by defender i if there exists t in t_steps such that:
      1) ||(p_c + u*t) - (p_i + v_i*t)|| <= r0 + 0.5 * a_max * max(0, t - tau)^2
      2) (when a_max > 0) ||(p_c + u*t) - p_i|| <= r0 + v_max * t
    """
    n_def = def_xy.shape[0]
    n_grid = u_grid.shape[0]
    if n_def == 0 or n_grid == 0:
        return np.zeros((n_def, n_grid), dtype=bool)

    # Active acceleration radius per step: (K,)
    t_act = np.maximum(0.0, t_steps - tau)
    r_kin = r0 + 0.5 * a_max * (t_act * t_act)  # (K,)
    r_kin2 = r_kin * r_kin
    r_vmax2 = (r0 + v_max * t_steps) ** 2  # (K,)

    # Relative initial displacement: p_c - p_i -> (N_def, 2)
    dp = carrier_xy[None, :] - def_xy  # (N_def, 2)
    covered = np.zeros((n_def, n_grid), dtype=bool)

    # Loop over K (~16) time steps to keep peak memory tiny and cache-hot
    for k in range(t_steps.shape[0]):
        t = float(t_steps[k])
        # Relative velocity (u - v_i): (N_def, G, 2)
        # x_rel(t) = dp + (u - v_i) * t = (dp - v_i * t)[:, None, :] + (u * t)[None, :, :]
        base_kin = dp - def_v * t  # (N_def, 2)
        ut = u_grid * t  # (G, 2)
        rx = base_kin[:, None, 0] + ut[None, :, 0]
        ry = base_kin[:, None, 1] + ut[None, :, 1]
        hit = (rx * rx + ry * ry) <= r_kin2[k]
        if a_max > 0.0:
            # Also enforce defender cannot exceed physical top speed v_max from p_i
            dx_tot = dp[:, None, 0] + ut[None, :, 0]
            dy_tot = dp[:, None, 1] + ut[None, :, 1]
            hit &= (dx_tot * dx_tot + dy_tot * dy_tot) <= r_vmax2[k]
        covered |= hit

    return covered


def _compute_pass_ray_coverage(
    carrier_xy: np.ndarray,
    passes_xy: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    pass_speed_mps: float,
    n_time_steps: int,
    r0: float,
    tau: float,
    a_max: float,
    v_max: float,
    passes_v: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute boolean coverage matrix (N_def, K_pass) for candidate passing rays.

    For each pass k to p_k (optionally led by passes_v), ball speed v_b defines
    flight time T_k = dist / v_b and velocity u_k = v_b * d_hat_k. Defender i
    intercepts pass k iff u_k in VO_i^{T_k}.
    """
    n_def = def_xy.shape[0]
    n_pass = passes_xy.shape[0]
    if n_def == 0 or n_pass == 0:
        return np.zeros((n_def, n_pass), dtype=bool)

    rel = passes_xy - carrier_xy[None, :]  # (K_pass, 2)
    dist = np.hypot(rel[:, 0], rel[:, 1])  # (K_pass,)
    t_flight = np.clip(dist / max(pass_speed_mps, 1.0), 0.05, 3.0)

    if passes_v is not None:
        target_xy = passes_xy + passes_v * (0.5 * t_flight[:, None])
        rel = target_xy - carrier_xy[None, :]
        dist = np.hypot(rel[:, 0], rel[:, 1])
        t_flight = np.clip(dist / max(pass_speed_mps, 1.0), 0.05, 3.0)

    # Sample fractional times s in (0, 1] along each pass flight
    s_steps = np.linspace(1.0 / n_time_steps, 1.0, n_time_steps, dtype=np.float64)
    dp = carrier_xy[None, :] - def_xy  # (N_def, 2)
    covered = np.zeros((n_def, n_pass), dtype=bool)

    for s in s_steps:
        t = s * t_flight  # (K_pass,)
        t_act = np.maximum(0.0, t - tau)
        r_kin2 = (r0 + 0.5 * a_max * (t_act * t_act)) ** 2  # (K_pass,)
        r_vmax2 = (r0 + v_max * t) ** 2  # (K_pass,)

        # Ball position at time t relative to p_c is s * rel
        ball_offset = s * rel  # (K_pass, 2)
        # Position relative to projected defender p_i + v_i * t
        rx = dp[:, None, 0] + ball_offset[None, :, 0] - def_v[:, None, 0] * t[None, :]
        ry = dp[:, None, 1] + ball_offset[None, :, 1] - def_v[:, None, 1] * t[None, :]
        hit = (rx * rx + ry * ry) <= r_kin2[None, :]
        if a_max > 0.0:
            dx_tot = dp[:, None, 0] + ball_offset[None, :, 0]
            dy_tot = dp[:, None, 1] + ball_offset[None, :, 1]
            hit &= (dx_tot * dx_tot + dy_tot * dy_tot) <= r_vmax2[None, :]
        covered |= hit

    return covered


def _exact_shapley(
    cov: np.ndarray, weights: Optional[np.ndarray] = None
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact linear-time Shapley attribution for set-cover games.

    Given binary coverage matrix cov of shape (M_agents, G) and non-negative weights (G,):
      v(S) = sum_{u in union_{i in S} cov_i} w_u / sum_u w_u
      phi_i = sum_{u: cov[i, u]} (w_u / m(u)) / sum_u w_u
      unique_i = sum_{u: cov[i, u] and m(u) == 1} w_u / sum_u w_u
      shared_i = phi_i - unique_i
    """
    m_agents, n_items = cov.shape
    if n_items == 0:
        z = np.zeros(m_agents, dtype=np.float64)
        return 0.0, z, z.copy(), z.copy()

    if weights is None:
        w = np.ones(n_items, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        z = np.zeros(m_agents, dtype=np.float64)
        return 0.0, z, z.copy(), z.copy()

    mult = cov.sum(axis=0)  # (G,)
    covered_any = mult > 0
    total = float(w[covered_any].sum() / w_sum)

    inv_mult = np.zeros(n_items, dtype=np.float64)
    inv_mult[covered_any] = w[covered_any] / mult[covered_any]
    phi = (cov @ inv_mult) / w_sum

    uniq_w = np.where(mult == 1, w, 0.0)
    unique = (cov @ uniq_w) / w_sum
    shared = phi - unique
    return total, phi, unique, shared


def press_cone(
    carrier_xy: np.ndarray,
    carrier_v: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    passes_xy: Optional[np.ndarray] = None,
    passes_xt: Optional[np.ndarray] = None,
    passes_v: Optional[np.ndarray] = None,
    config: Optional[PressConeConfig] = None,
) -> PressConeResult:
    """Evaluate PressCone carry & pass velocity-space closure + exact Shapley values.

    Coordinates must be oriented so the carrier's team attacks toward +x on
    [-pitch_length/2, +pitch_length/2] x [-pitch_width/2, +pitch_width/2].
    """
    cfg = config or PressConeConfig()
    c_xy = np.asarray(carrier_xy, dtype=np.float64).reshape(2)
    c_v = np.asarray(carrier_v, dtype=np.float64).reshape(2)
    d_xy = np.asarray(def_xy, dtype=np.float64).reshape(-1, 2)
    d_v = np.asarray(def_v, dtype=np.float64).reshape(-1, 2)
    n_def = d_xy.shape[0]

    d_min = (
        float(np.min(np.hypot(d_xy[:, 0] - c_xy[0], d_xy[:, 1] - c_xy[1])))
        if n_def > 0
        else float("inf")
    )

    # 1. Build carrier feasible escape velocity set U_carry
    u_base = make_velocity_grid(cfg.carrier_vmax_mps, cfg.grid_step_mps)
    if cfg.carrier_accel_mps2 is not None:
        max_dv = cfg.carrier_accel_mps2 * cfg.carrier_steer_horizon_s
        dv2 = (u_base[:, 0] - c_v[0]) ** 2 + (u_base[:, 1] - c_v[1]) ** 2
        feas_mask = dv2 <= (max_dv * max_dv + 1e-9)
        u_grid = u_base[feas_mask]
        if u_grid.shape[0] < 10:
            # Fallback if carrier speed exceeds vmax + max_dv due to tracking spike
            u_grid = u_base
    else:
        u_grid = u_base

    # 2. Compute defender VO coverage on U_carry
    t_steps = np.linspace(
        cfg.horizon_s / cfg.n_time_steps, cfg.horizon_s, cfg.n_time_steps, dtype=np.float64
    )
    def_cov = _compute_vo_coverage(
        c_xy,
        u_grid,
        d_xy,
        d_v,
        t_steps,
        r0=cfg.capture_radius_m,
        tau=cfg.reaction_delay_s,
        a_max=cfg.def_accel_mps2,
        v_max=cfg.def_vmax_mps,
    )

    # 3. Touchline boundary VO ("11th defender")
    end_x = c_xy[0] + u_grid[:, 0] * cfg.horizon_s
    end_y = c_xy[1] + u_grid[:, 1] * cfg.horizon_s
    half_l = 0.5 * cfg.pitch_length
    half_w = 0.5 * cfg.pitch_width
    bnd_cov = (np.abs(end_x) > half_l) | (np.abs(end_y) > half_w)  # (G,)
    inbounds_mask = ~bnd_cov
    forward_mask = u_grid[:, 0] > 0.0
    backward_mask = ~forward_mask

    # 4. Exact Shapley attribution (full U_carry, with or without boundary agent)
    if cfg.include_boundary:
        full_cov = np.vstack([def_cov, bnd_cov[None, :]])
        total, phi_all, uniq_all, sh_all = _exact_shapley(full_cov)
        phi_def, phi_bnd = phi_all[:n_def], float(phi_all[n_def])
        uniq_def, uniq_bnd = uniq_all[:n_def], float(uniq_all[n_def])
        sh_def, sh_bnd = sh_all[:n_def], float(sh_all[n_def])
    else:
        total, phi_def, uniq_def, sh_def = _exact_shapley(def_cov)
        phi_bnd = uniq_bnd = sh_bnd = 0.0
        full_cov = def_cov

    def_only_total = float(def_cov.any(axis=0).mean()) if u_grid.shape[0] > 0 else 0.0

    # Dual touchline accounting: in-bounds-only defender closure & Shapley
    inb_cov = def_cov[:, inbounds_mask]
    inb_total, phi_inb, uniq_inb, _ = _exact_shapley(inb_cov)

    # Forward & backward closure splits
    fwd_total = (
        float(full_cov[:, forward_mask].any(axis=0).mean())
        if forward_mask.any()
        else 0.0
    )
    fwd_inb_mask = forward_mask & inbounds_mask
    fwd_inb_total = (
        float(def_cov[:, fwd_inb_mask].any(axis=0).mean())
        if fwd_inb_mask.any()
        else 0.0
    )
    bwd_total = (
        float(full_cov[:, backward_mask].any(axis=0).mean())
        if backward_mask.any()
        else 0.0
    )

    # 5. Pass-ray unification
    if passes_xy is not None and len(passes_xy) > 0:
        p_xy = np.asarray(passes_xy, dtype=np.float64).reshape(-1, 2)
        p_v = (
            np.asarray(passes_v, dtype=np.float64).reshape(-1, 2)
            if passes_v is not None
            else None
        )
        pass_cov = _compute_pass_ray_coverage(
            c_xy,
            p_xy,
            d_xy,
            d_v,
            pass_speed_mps=cfg.pass_speed_mps,
            n_time_steps=cfg.n_time_steps,
            r0=cfg.capture_radius_m,
            tau=cfg.reaction_delay_s,
            a_max=cfg.def_accel_mps2,
            v_max=cfg.def_vmax_mps,
            passes_v=p_v,
        )
        pass_unw, pass_phi, pass_uniq, _ = _exact_shapley(pass_cov)
        if passes_xt is not None:
            xt_w = np.clip(np.asarray(passes_xt, dtype=np.float64), 0.0, None)
            if xt_w.sum() > 0:
                pass_xt, _, _, _ = _exact_shapley(pass_cov, weights=xt_w)
            else:
                pass_xt = pass_unw
        else:
            pass_xt = pass_unw
        pass_blocked = pass_cov.any(axis=0)
        n_pass = p_xy.shape[0]
    else:
        n_pass = 0
        pass_unw = float("nan")
        pass_xt = float("nan")
        pass_phi = np.zeros(n_def, dtype=np.float64)
        pass_uniq = np.zeros(n_def, dtype=np.float64)
        pass_blocked = np.zeros(0, dtype=bool)

    return PressConeResult(
        carry_closure_total=total,
        carry_closure_defenders_only=def_only_total,
        carry_closure_inbounds=inb_total,
        carry_closure_forward=fwd_total,
        carry_closure_forward_inbounds=fwd_inb_total,
        carry_closure_backward=bwd_total,
        shapley_defenders=phi_def,
        shapley_boundary=phi_bnd,
        unique_defenders=uniq_def,
        unique_boundary=uniq_bnd,
        shared_defenders=sh_def,
        shared_boundary=sh_bnd,
        shapley_inbounds_defenders=phi_inb,
        unique_inbounds_defenders=uniq_inb,
        n_pass_options=n_pass,
        pass_closure_unweighted=pass_unw,
        pass_closure_xt=pass_xt,
        pass_shapley_defenders=pass_phi,
        pass_unique_defenders=pass_uniq,
        pass_blocked_mask=pass_blocked,
        n_grid_total=int(u_grid.shape[0]),
        n_grid_inbounds=int(inbounds_mask.sum()),
        n_grid_forward=int(forward_mask.sum()),
        d_min=d_min,
    )
