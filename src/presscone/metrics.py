"""Downstream pressing metrics, outcome attribution, and counterfactual optimization helpers.

Built directly on top of ``presscone.core.press_cone`` with zero ML dependencies:
  - ``press_cone_event_features``: flat schema ready to enrich SkillCorner ``dynamic_events``
  - ``attribute_press_credit``: distribute regain/forced-backward value across all pressers
  - ``optimize_press_velocity``: physically constrained approach-angle counterfactual solver
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .core import PressConeConfig, PressConeResult, press_cone


def press_cone_event_features(
    res: PressConeResult,
    def_ids: Optional[Sequence[Any]] = None,
    active_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Return a flat feature dictionary ready to append onto event tables (e.g. SkillCorner).

    Separates 1st-presser credit (``phi_1st``), indirect supporting-defender credit
    (``phi_support = phi_2nd + phi_3plus``), touchline help (``phi_boundary``), and
    pressing-unit complementarity (``unique_defenders_total / carry_closure_defenders_only``).
    """
    phi = np.asarray(res.shapley_defenders, dtype=np.float64)
    uniq = np.asarray(res.unique_defenders, dtype=np.float64)
    shared = np.asarray(res.shared_defenders, dtype=np.float64)
    order = np.argsort(-phi) if len(phi) > 0 else np.zeros(0, dtype=int)

    phi_1st = float(phi[order[0]]) if len(order) >= 1 else 0.0
    phi_2nd = float(phi[order[1]]) if len(order) >= 2 else 0.0
    phi_3plus = float(phi[order[2:]].sum()) if len(order) >= 3 else 0.0
    phi_support = phi_2nd + phi_3plus

    uniq_def_sum = float(uniq.sum()) if len(uniq) > 0 else 0.0
    shared_def_sum = float(shared.sum()) if len(shared) > 0 else 0.0
    def_total = float(res.carry_closure_defenders_only)
    complementarity = float(uniq_def_sum / def_total) if def_total > 1e-9 else 0.0

    top_id = def_ids[int(order[0])] if (def_ids is not None and len(order) >= 1 and phi_1st > 0) else None
    second_id = (
        def_ids[int(order[1])]
        if (def_ids is not None and len(order) >= 2 and phi_2nd > active_threshold)
        else None
    )

    n_passes_blocked = int(res.pass_blocked_mask.sum()) if res.n_pass_options > 0 else 0
    return {
        "carry_closure_total": float(res.carry_closure_total),
        "carry_closure_defenders_only": def_total,
        "carry_closure_inbounds": float(res.carry_closure_inbounds),
        "carry_closure_forward": float(res.carry_closure_forward),
        "carry_closure_forward_inbounds": float(res.carry_closure_forward_inbounds),
        "carry_closure_backward": float(res.carry_closure_backward),
        "d_min": float(res.d_min),
        "phi_1st": phi_1st,
        "phi_2nd": phi_2nd,
        "phi_3plus": phi_3plus,
        "phi_support": phi_support,
        "phi_boundary": float(res.shapley_boundary),
        "unique_defenders_total": uniq_def_sum,
        "shared_defenders_total": shared_def_sum,
        "complementarity_ratio": complementarity,
        "n_active_defenders": int((phi > active_threshold).sum()),
        "n_pass_options": int(res.n_pass_options),
        "n_passes_blocked": n_passes_blocked,
        "pass_closure_unweighted": float(res.pass_closure_unweighted),
        "pass_closure_xt": float(res.pass_closure_xt),
        "top_presser_id": top_id,
        "second_presser_id": second_id,
    }


def attribute_press_credit(
    res: PressConeResult,
    def_ids: Optional[Sequence[Any]] = None,
    outcome_value: float = 1.0,
    pass_weight: float = 0.0,
    include_boundary: bool = False,
) -> Dict[Any, float]:
    """Distribute a press outcome value (e.g. regain or forced backward pass) across agents.

    By default distributes ``outcome_value`` proportionally to defenders' exact carry Shapley
    credit (and optionally blends in ``pass_shapley_defenders`` when ``pass_weight > 0``).
    Total attributed credit equals ``outcome_value`` whenever at least one agent has positive
    coverage.
    """
    n_def = len(res.shapley_defenders)
    keys = list(def_ids) if def_ids is not None else list(range(n_def))
    if len(keys) != n_def:
        raise ValueError(f"Expected {n_def} def_ids, got {len(keys)}.")

    carry_w = np.asarray(res.shapley_defenders, dtype=np.float64).copy()
    if pass_weight > 0.0 and res.n_pass_options > 0:
        pass_w = np.asarray(res.pass_shapley_defenders, dtype=np.float64)
        raw = (1.0 - pass_weight) * carry_w + pass_weight * pass_w
    else:
        raw = carry_w

    bnd_w = (1.0 - pass_weight) * float(res.shapley_boundary) if include_boundary else 0.0
    denom = float(raw.sum()) + bnd_w
    if denom <= 1e-12:
        out: Dict[Any, float] = {k: 0.0 for k in keys}
        if include_boundary:
            out["touchline"] = 0.0
        return out

    out = {k: float(outcome_value * raw[i] / denom) for i, k in enumerate(keys)}
    if include_boundary:
        out["touchline"] = float(outcome_value * bnd_w / denom)
    return out


@dataclass
class PressOptimizationResult:
    """Result of a physically constrained single-defender velocity counterfactual."""

    def_idx: int
    baseline_v: np.ndarray
    optimal_v: np.ndarray
    baseline_result: PressConeResult
    optimal_result: PressConeResult
    baseline_objective: float
    optimal_objective: float
    delta_objective: float
    delta_total_closure: float
    delta_forward_closure: float
    delta_pass_closure: float


def _score_objective(
    res: PressConeResult,
    forward_weight: float,
    total_weight: float,
    pass_weight: float,
) -> float:
    score = forward_weight * float(res.carry_closure_forward) + total_weight * float(
        res.carry_closure_total
    )
    if pass_weight > 0.0 and res.n_pass_options > 0 and np.isfinite(res.pass_closure_xt):
        score += pass_weight * float(res.pass_closure_xt)
    return float(score)


def optimize_press_velocity(
    carrier_xy: np.ndarray,
    carrier_v: np.ndarray,
    def_xy: np.ndarray,
    def_v: np.ndarray,
    def_idx: int = 0,
    passes_xy: Optional[np.ndarray] = None,
    passes_xt: Optional[np.ndarray] = None,
    passes_v: Optional[np.ndarray] = None,
    config: Optional[PressConeConfig] = None,
    dt_adjust_s: float = 0.5,
    forward_weight: float = 0.5,
    total_weight: float = 0.25,
    pass_weight: float = 0.25,
    n_angles: int = 24,
    n_radii: int = 4,
) -> PressOptimizationResult:
    """Find the physically reachable velocity adjustment for one defender maximizing press closure.

    Constrains candidate velocities ``v_new`` to the physically reachable set:
      1) ``||v_new - v_cur|| <= config.def_accel_mps2 * dt_adjust_s``
      2) ``||v_new|| <= config.def_vmax_mps``

    Runs in a few milliseconds by exploiting PressCone's microsecond evaluation speed.
    """
    cfg = config or PressConeConfig()
    d_xy = np.asarray(def_xy, dtype=np.float64).reshape(-1, 2)
    d_v = np.asarray(def_v, dtype=np.float64).reshape(-1, 2).copy()
    if def_idx < 0 or def_idx >= len(d_xy):
        raise IndexError(f"def_idx={def_idx} out of bounds for {len(d_xy)} defenders.")

    base_res = press_cone(
        carrier_xy=carrier_xy,
        carrier_v=carrier_v,
        def_xy=d_xy,
        def_v=d_v,
        passes_xy=passes_xy,
        passes_xt=passes_xt,
        passes_v=passes_v,
        config=cfg,
    )
    base_obj = _score_objective(base_res, forward_weight, total_weight, pass_weight)

    v0 = d_v[def_idx].copy()
    max_dv = max(0.0, float(cfg.def_accel_mps2) * float(dt_adjust_s))
    vmax = float(cfg.def_vmax_mps)

    # Candidate reachable velocities: baseline + concentric rings inside ||dv|| <= max_dv
    candidates = [v0]
    if max_dv > 1e-6:
        angles = np.linspace(0.0, 2.0 * np.pi, max(4, int(n_angles)), endpoint=False)
        radii = np.linspace(max_dv / max(1, int(n_radii)), max_dv, max(1, int(n_radii)))
        for r in radii:
            for ang in angles:
                vc = v0 + np.array([r * np.cos(ang), r * np.sin(ang)], dtype=np.float64)
                spd = float(np.hypot(vc[0], vc[1]))
                if spd > vmax:
                    vc = vc * (vmax / spd)
                candidates.append(vc)

    best_v = v0
    best_res = base_res
    best_obj = base_obj

    trial_v = d_v.copy()
    for vc in candidates[1:]:
        trial_v[def_idx] = vc
        cand_res = press_cone(
            carrier_xy=carrier_xy,
            carrier_v=carrier_v,
            def_xy=d_xy,
            def_v=trial_v,
            passes_xy=passes_xy,
            passes_xt=passes_xt,
            passes_v=passes_v,
            config=cfg,
        )
        cand_obj = _score_objective(cand_res, forward_weight, total_weight, pass_weight)
        if cand_obj > best_obj + 1e-9:
            best_obj = cand_obj
            best_v = vc.copy()
            best_res = cand_res

    base_pass = float(base_res.pass_closure_xt) if np.isfinite(base_res.pass_closure_xt) else 0.0
    opt_pass = float(best_res.pass_closure_xt) if np.isfinite(best_res.pass_closure_xt) else 0.0

    return PressOptimizationResult(
        def_idx=int(def_idx),
        baseline_v=v0,
        optimal_v=best_v,
        baseline_result=base_res,
        optimal_result=best_res,
        baseline_objective=base_obj,
        optimal_objective=best_obj,
        delta_objective=float(best_obj - base_obj),
        delta_total_closure=float(best_res.carry_closure_total - base_res.carry_closure_total),
        delta_forward_closure=float(best_res.carry_closure_forward - base_res.carry_closure_forward),
        delta_pass_closure=float(opt_pass - base_pass),
    )
