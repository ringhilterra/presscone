"""Locked 15-Match Held-Out Evaluation for PressCone (DEV-Frozen Physics).

Strict split discipline:
  - DEV_MATCH_IDS (5 matches): used ONLY to freeze physics constants and fit
    standardization/logistic weights when evaluating out-of-sample on holdout,
    AND we also run strict LOMO within the 15 locked holdout matches.
  - HOLDOUT_MATCH_IDS (15 matches): strictly untouched during development.

Reports:
  - Univariate zero-ML AUROC + match-clustered 95% bootstrap CIs (B=1000)
  - Context-adjusted LOMO AUROC within the 15 held-out matches + k/15 match wins
  - Also strict Dev-Trained -> 15-Holdout-Tested AUROC (zero fitting on holdout!)
  - Within-match circular-shift placebo on all 15 held-out matches
  - Broadcast FOV cleanliness audit (active Shapley contributors vs all-10 block)
  - Role/zone Shapley attribution & Unique vs Shared redundancy decomposition
  - Player-level match-to-match ICC check (honest 20-match stability audit)
  - Top camera-detected A-League press-trap clip candidates for Figure 1
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from presscone import PressConeConfig, press_cone
from presscone.data import DEV_MATCH_IDS, extract_possession_snapshots, list_match_ids, load_match

# Frozen on 5-match DEV kill-gate (NEVER tuned on holdout)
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

STATIC_CFG = PressConeConfig(
    horizon_s=1.2,
    capture_radius_m=1.3,
    reaction_delay_s=0.0,
    def_accel_mps2=0.0,
    def_vmax_mps=8.5,
    carrier_vmax_mps=6.5,
    carrier_accel_mps2=4.5,
    carrier_steer_horizon_s=0.8,
    pass_speed_mps=15.0,
    n_time_steps=16,
    grid_step_mps=0.35,
    include_boundary=True,
)


def list_all_match_ids(cup_dir: Path | None = None) -> list[int]:
    return list_match_ids(cup_dir)


def score_match(match_id: int) -> tuple[pd.DataFrame, list[dict]]:
    m = load_match(match_id)
    snaps = extract_possession_snapshots(m, eval_offset_frames=0, min_d_min=1.5)
    n_s = len(snaps)
    rows = []
    clip_candidates = []

    for idx, s in enumerate(snaps):
        c_cfg = PressConeConfig(
            **{**FROZEN_CFG.__dict__, "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"]}
        )
        s_cfg = PressConeConfig(
            **{**STATIC_CFG.__dict__, "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"]}
        )

        p_xy = s["passes_xy"]
        p_xt = s["passes_xt"]
        fwd_m = (p_xy[:, 0] - s["carrier_xy"][0]) > 2.0 if len(p_xy) else np.zeros(0, dtype=bool)
        n_fwd = int(fwd_m.sum())

        res = press_cone(
            s["carrier_xy"], s["carrier_v"], s["def_xy"], s["def_v"],
            passes_xy=p_xy, passes_xt=p_xt, config=c_cfg,
        )
        rst = press_cone(
            s["carrier_xy"], s["carrier_v"], s["def_xy"], np.zeros_like(s["def_v"]),
            passes_xy=p_xy, passes_xt=p_xt, config=s_cfg,
        )

        # Within-match circular-shift placebo (+50 possessions away)
        donor = snaps[(idx + 50) % n_s]
        rpl = press_cone(
            s["carrier_xy"], s["carrier_v"], donor["def_xy"], donor["def_v"],
            passes_xy=p_xy, passes_xt=p_xt, config=c_cfg,
        )

        pc_pf = float(res.pass_blocked_mask[fwd_m].mean()) if n_fwd > 0 else 1.0
        st_pf = float(rst.pass_blocked_mask[fwd_m].mean()) if n_fwd > 0 else 1.0
        pl_pf = float(rpl.pass_blocked_mask[fwd_m].mean()) if n_fwd > 0 else 1.0
        pc_open_fwd = int((~res.pass_blocked_mask[fwd_m]).sum()) if n_fwd > 0 else 0
        st_open_fwd = int((~rst.pass_blocked_mask[fwd_m]).sum()) if n_fwd > 0 else 0

        phi_def = res.shapley_defenders
        uniq_def = res.unique_defenders
        order = np.argsort(-phi_def)
        phi_1st = float(phi_def[order[0]]) if len(order) >= 1 else 0.0
        phi_2nd = float(phi_def[order[1]]) if len(order) >= 2 else 0.0
        phi_3plus = float(phi_def[order[2:]].sum()) if len(order) >= 3 else 0.0
        phi_bnd = res.shapley_boundary
        n_active_def = int((phi_def > 0.01).sum())
        top_def_id = int(s["def_ids"][order[0]]) if len(order) >= 1 else -1
        second_def_id = int(s["def_ids"][order[1]]) if len(order) >= 2 else -1

        active_mask = phi_def > 0.01
        active_all_det = bool(s["def_det"][active_mask].all()) if active_mask.any() else True
        seen_active = bool(s["carrier_detected"] and active_all_det)

        row = {
            "match_id": match_id,
            "event_id": s["event_id"],
            "frame": s["frame"],
            "x_c": float(s["carrier_xy"][0]),
            "y_c": float(s["carrier_xy"][1]),
            "abs_y_c": float(abs(s["carrier_xy"][1])),
            "carrier_speed": s["carrier_speed"],
            "d_min": s["d_min"],
            "neg_d_min": -s["d_min"],
            "v_close_near": s["v_close_near"],
            "n_def_5m": s["n_def_5m"],
            "n_def_10m": s["n_def_10m"],
            "sk_pressure": s["sk_pressure"],
            "sk_n_po_start": s["sk_n_po_start"],
            "sk_n_po_ahead": s["sk_n_po_ahead"],
            "n_fwd_po": n_fwd,
            "has_fwd_po": int(n_fwd > 0),
            # PressCone
            "pc_total": res.carry_closure_total,
            "pc_inb": res.carry_closure_inbounds,
            "pc_fwd": res.carry_closure_forward,
            "pc_fwd_inb": res.carry_closure_forward_inbounds,
            "pc_bwd": res.carry_closure_backward,
            "pc_pf": pc_pf,
            "pc_open_fwd": pc_open_fwd,
            # Shapley decomposition
            "phi_1st": phi_1st,
            "phi_2nd": phi_2nd,
            "phi_3plus": phi_3plus,
            "phi_support": phi_2nd + phi_3plus,
            "phi_bnd": phi_bnd,
            "uniq_sum": float(uniq_def.sum() + res.unique_boundary),
            "shared_sum": float(res.shared_defenders.sum() + res.shared_boundary),
            "n_active_def": n_active_def,
            "top_def_id": top_def_id,
            "second_def_id": second_def_id,
            # Static-disk baseline
            "st_total": rst.carry_closure_total,
            "st_inb": rst.carry_closure_inbounds,
            "st_fwd": rst.carry_closure_forward,
            "st_bwd": rst.carry_closure_backward,
            "st_pf": st_pf,
            "st_open_fwd": st_open_fwd,
            # Placebo
            "pl_total": rpl.carry_closure_total,
            "pl_inb": rpl.carry_closure_inbounds,
            "pl_fwd": rpl.carry_closure_forward,
            "pl_bwd": rpl.carry_closure_backward,
            "pl_pf": pl_pf,
            # FOV flags
            "carrier_det": s["carrier_detected"],
            "active_all_det": active_all_det,
            "seen_active": seen_active,
            "all10_det": s["all10_detected"],
            # Targets
            "turnover_4s": s["turnover_4s"],
            "no_prog_escape_4s": s["no_prog_escape_4s"],
            "forced_bwd_or_loss": s["forced_bwd_or_loss"],
            "forced_bwd_pass": s["forced_bwd_pass"],
            "line_break_conceded": s["line_break_conceded"],
        }
        rows.append(row)

        # Save rich candidate clips for Figure 1 (strictly 100% seen active contributors,
        # vivid multi-defender + touchline trap in wide/mid-high zone!)
        if (
            seen_active
            and 2.2 <= s["d_min"] <= 5.0
            and n_active_def >= 2
            and res.carry_closure_total >= 0.72
            and res.carry_closure_total <= 0.94
            and phi_2nd >= 0.14
            and phi_bnd >= 0.12
            and len(p_xy) >= 2
            and (s["forced_bwd_pass"] == 1 or s["turnover_4s"] == 1)
        ):
            clip_candidates.append(
                {
                    "match_id": match_id,
                    "event_id": s["event_id"],
                    "frame": s["frame"],
                    "x_c": float(s["carrier_xy"][0]),
                    "y_c": float(s["carrier_xy"][1]),
                    "d_min": round(s["d_min"], 2),
                    "pc_total": round(res.carry_closure_total, 3),
                    "pc_fwd": round(res.carry_closure_forward, 3),
                    "phi_1st": round(phi_1st, 3),
                    "phi_2nd": round(phi_2nd, 3),
                    "phi_3plus": round(phi_3plus, 3),
                    "phi_bnd": round(phi_bnd, 3),
                    "n_active_def": n_active_def,
                    "n_pass": len(p_xy),
                    "n_fwd_po": n_fwd,
                    "pc_pf": round(pc_pf, 3),
                    "forced_bwd_pass": s["forced_bwd_pass"],
                    "turnover_4s": s["turnover_4s"],
                }
            )

    return pd.DataFrame(rows), clip_candidates


def cluster_bootstrap_auc(
    df: pd.DataFrame,
    scores_a: np.ndarray,
    scores_b: np.ndarray | None,
    y: np.ndarray,
    match_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Match-clustered bootstrap 95% CI for AUROC and (optional) ΔAUROC = A - B."""
    rng = np.random.default_rng(seed)
    uniq_m = np.unique(match_ids)
    m_to_idx = {m: np.where(match_ids == m)[0] for m in uniq_m}

    auc_a = float(roc_auc_score(y, scores_a))
    auc_b = float(roc_auc_score(y, scores_b)) if scores_b is not None else None
    delta = (auc_a - auc_b) if auc_b is not None else None

    boot_a = []
    boot_d = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq_m, size=len(uniq_m), replace=True)
        idx = np.concatenate([m_to_idx[m] for m in drawn])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aa = roc_auc_score(yb, scores_a[idx])
        boot_a.append(aa)
        if scores_b is not None:
            bb = roc_auc_score(yb, scores_b[idx])
            boot_d.append(aa - bb)

    out = {
        "auc": auc_a,
        "ci_low": float(np.percentile(boot_a, 2.5)),
        "ci_high": float(np.percentile(boot_a, 97.5)),
    }
    if scores_b is not None:
        out["baseline_auc"] = auc_b
        out["delta"] = float(delta)
        out["delta_ci_low"] = float(np.percentile(boot_d, 2.5))
        out["delta_ci_high"] = float(np.percentile(boot_d, 97.5))
    return out


def eval_lomo_and_dev2holdout(
    dev_df: pd.DataFrame,
    hold_df: pd.DataFrame,
    cols: list[str],
    tgt: str,
) -> tuple[np.ndarray, dict[int, float], np.ndarray, pd.DataFrame]:
    """Return (lomo_preds, lomo_per_match, dev_trained_preds, valid_hold_sub)."""
    hsub = hold_df[cols + [tgt, "match_id"]].dropna()
    hsub = hsub[hsub[tgt].isin([0, 1])].reset_index(drop=True)

    # 1. Strict Dev-Trained -> 15-Holdout-Tested (zero fitting on holdout!)
    dsub = dev_df[cols + [tgt]].dropna()
    dsub = dsub[dsub[tgt].isin([0, 1])]
    sc_d = StandardScaler()
    clf_d = LogisticRegression(max_iter=500).fit(
        sc_d.fit_transform(dsub[cols].to_numpy(dtype=float)),
        dsub[tgt].to_numpy(dtype=int),
    )
    dev2hold_preds = clf_d.predict_proba(
        sc_d.transform(hsub[cols].to_numpy(dtype=float))
    )[:, 1]

    # 2. 15-fold LOMO within holdout
    lomo_preds = np.zeros(len(hsub), dtype=np.float64)
    per_match = {}
    for mid in sorted(hsub["match_id"].unique()):
        tr = (hsub["match_id"] != mid).to_numpy()
        te = (hsub["match_id"] == mid).to_numpy()
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=500).fit(
            sc.fit_transform(hsub.loc[tr, cols].to_numpy(dtype=float)),
            hsub.loc[tr, tgt].to_numpy(dtype=int),
        )
        p = clf.predict_proba(sc.transform(hsub.loc[te, cols].to_numpy(dtype=float)))[:, 1]
        lomo_preds[te] = p
        per_match[int(mid)] = float(roc_auc_score(hsub.loc[te, tgt].to_numpy(dtype=int), p))

    return lomo_preds, per_match, dev2hold_preds, hsub


def compute_player_icc(full_df: pd.DataFrame) -> dict:
    """Honest 20-match player-level match-to-match stability check (ICC(1,1))."""
    # Per-match mean Shapley credit for defenders when they are top-1 or top-2 contributor
    # Build (player_id, match_id) table of mean phi_1st when nearest/top contributor
    sub = full_df[full_df["pc_total"] > 0.05].copy()
    agg = (
        sub.groupby(["top_def_id", "match_id"])
        .agg(mean_phi=("phi_1st", "mean"), n_ev=("phi_1st", "size"))
        .reset_index()
    )
    agg = agg[agg["n_ev"] >= 10]
    counts = agg.groupby("top_def_id")["match_id"].nunique()
    valid_players = counts[counts >= 3].index
    agg = agg[agg["top_def_id"].isin(valid_players)]
    if len(valid_players) < 10:
        return {"n_players": int(len(valid_players)), "icc": None}

    # One-way random effects ICC(1,1)
    groups = [g["mean_phi"].to_numpy() for _, g in agg.groupby("top_def_id")]
    k_total = len(agg)
    n_groups = len(groups)
    grand_mean = agg["mean_phi"].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    ms_between = ss_between / (n_groups - 1)
    ms_within = ss_within / (k_total - n_groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    k0 = (k_total - (ns**2).sum() / k_total) / (n_groups - 1)
    icc = float((ms_between - ms_within) / (ms_between + (k0 - 1.0) * ms_within))
    # Spearman-Brown matches needed for ICC = 0.70
    matches_for_07 = (
        float((0.70 / (1.0 - 0.70)) * ((1.0 - icc) / max(icc, 1e-6))) if icc > 0 else float("inf")
    )
    return {
        "n_players": int(n_groups),
        "mean_matches_per_player": round(float(ns.mean()), 2),
        "icc_1_1": round(icc, 3),
        "matches_needed_for_070": round(matches_for_07, 1),
    }


def main():
    t0 = time.time()
    all_ids = list_all_match_ids()
    holdout_ids = [m for m in all_ids if m not in DEV_MATCH_IDS]
    print(f"DEV matches ({len(DEV_MATCH_IDS)}): {DEV_MATCH_IDS}")
    print(f"LOCKED HOLDOUT matches ({len(holdout_ids)}): {holdout_ids}\n")

    dfs = []
    all_clips = []
    for mid in all_ids:
        t1 = time.time()
        mdf, clips = score_match(mid)
        dfs.append(mdf)
        all_clips.extend(clips)
        tag = "DEV " if mid in DEV_MATCH_IDS else "HOLD"
        print(f"  [{tag}] Match {mid}: n={len(mdf):4d} | seen_active={mdf['seen_active'].mean():.1%} | {time.time()-t1:.1f}s")

    full_df = pd.concat(dfs, ignore_index=True)
    dev_df = full_df[full_df["match_id"].isin(DEV_MATCH_IDS)].copy()
    hold_df = full_df[full_df["match_id"].isin(holdout_ids)].copy()

    # Save scored parquet locally (gitignored) for fast figure generation
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_dir / "scored_20m.parquet", index=False)

    print(f"\nTotal scored: {len(full_df)} possessions (DEV={len(dev_df)}, HOLDOUT={len(hold_df)}) in {time.time()-t0:.1f}s")

    results: dict = {
        "n_dev": int(len(dev_df)),
        "n_holdout": int(len(hold_df)),
        "n_total": int(len(full_df)),
        "dev_match_ids": DEV_MATCH_IDS,
        "holdout_match_ids": holdout_ids,
        "fov_holdout": {
            "carrier_detected": float(hold_df["carrier_det"].mean()),
            "active_def_all_detected": float(hold_df["active_all_det"].mean()),
            "seen_active_total": float(hold_df["seen_active"].mean()),
            "all10_outfield_detected": float(hold_df["all10_det"].mean()),
        },
        "dynamic_range_holdout": {},
        "shapley_holdout": {},
        "targets_holdout": {},
        "seen_only_holdout": {},
        "support_incremental_holdout": {},
        "calibration_curves_holdout": {},
    }

    # Dynamic range
    for col in ["pc_total", "pc_inb", "pc_fwd", "pc_pf"]:
        s = hold_df[col].dropna()
        q = np.percentile(s, [10, 25, 50, 75, 90])
        results["dynamic_range_holdout"][col] = {
            "q25": round(float(q[1]), 3),
            "median": round(float(q[2]), 3),
            "q75": round(float(q[3]), 3),
            "iqr": round(float(q[3] - q[1]), 3),
            "peg_zero_one": round(float(((s <= 0.01) | (s >= 0.99)).mean()), 4),
        }

    # Shapley decomposition on 15-match holdout
    print("\n=== 15-MATCH HOLDOUT: BROADCAST FOV AUDIT ===")
    for k, v in results["fov_holdout"].items():
        print(f"  {k:28s}: {v:.1%}")

    print("\n=== 15-MATCH HOLDOUT: SHAPLEY CREDIT DECOMPOSITION ===")
    for label, mask in [
        ("all_active", hold_df["pc_total"] > 0.05),
        ("pressed_8m", (hold_df["d_min"] <= 8.0) & (hold_df["pc_total"] > 0.05)),
        ("multi_defender", (hold_df["n_active_def"] >= 2) & (hold_df["pc_total"] > 0.05)),
        ("wide_zone", (hold_df["abs_y_c"] >= 24.0) & (hold_df["pc_total"] > 0.05)),
        ("half_space", (hold_df["abs_y_c"] >= 14.0) & (hold_df["abs_y_c"] < 24.0) & (hold_df["pc_total"] > 0.05)),
        ("central_zone", (hold_df["abs_y_c"] < 14.0) & (hold_df["pc_total"] > 0.05)),
    ]:
        sub = hold_df[mask]
        tot = sub["pc_total"]
        d = {
            "n": int(len(sub)),
            "first": float((sub["phi_1st"] / tot).mean()),
            "second": float((sub["phi_2nd"] / tot).mean()),
            "third_plus": float((sub["phi_3plus"] / tot).mean()),
            "touchline": float((sub["phi_bnd"] / tot).mean()),
            "unique_share": float((sub["uniq_sum"] / tot).mean()),
            "shared_share": float((sub["shared_sum"] / tot).mean()),
        }
        results["shapley_holdout"][label] = d
        print(
            f"  {label:16s} (n={d['n']:5d}): 1st={d['first']:.1%} | 2nd={d['second']:.1%} | "
            f"3rd+={d['third_plus']:.1%} | Touchline={d['touchline']:.1%} | Shared={d['shared_share']:.1%}"
        )

    # Primary held-out model & univariate comparisons
    ctx = ["x_c", "abs_y_c", "carrier_speed"]
    base_simple = ctx + ["neg_d_min", "v_close_near", "n_def_5m", "n_def_10m"]
    base_po = base_simple + ["n_fwd_po", "has_fwd_po", "sk_n_po_start"]
    sk_only = ctx + ["sk_pressure", "sk_n_po_start", "sk_n_po_ahead"]
    sk_po = sk_only + ["n_fwd_po", "has_fwd_po"]
    stat_carry = ["st_total", "st_inb", "st_fwd", "st_bwd"]
    stat_all = stat_carry + ["st_pf", "st_open_fwd"]
    pc_carry = ["pc_total", "pc_inb", "pc_fwd", "pc_bwd"]
    pc_all = pc_carry + ["pc_pf", "pc_open_fwd"]
    pl_all = ["pl_total", "pl_inb", "pl_fwd", "pl_bwd"]

    print("\n=== 15-MATCH HOLDOUT: HEADLINE EVALUATION (MATCH-CLUSTERED 95% CIs) ===")
    for tgt in ["forced_bwd_pass", "no_prog_escape_4s", "forced_bwd_or_loss", "turnover_4s"]:
        valid = hold_df[hold_df[tgt].isin([0, 1])].copy()
        y_all = valid[tgt].to_numpy(dtype=int)
        m_all = valid["match_id"].to_numpy()
        print(f"\n--- Target: {tgt} (n={len(valid)}, pos={y_all.mean():.1%}) ---")

        # 1. Zero-ML Univariate AUCs with match-clustered 95% CIs
        uni_res = {}
        for col in ["pc_total", "pc_inb", "pc_fwd", "st_total", "neg_d_min", "n_def_10m", "sk_pressure", "pl_inb"]:
            sv = valid[[col, tgt, "match_id"]].dropna()
            ci = cluster_bootstrap_auc(
                sv, sv[col].to_numpy(dtype=float), None, sv[tgt].to_numpy(dtype=int), sv["match_id"].to_numpy()
            )
            uni_res[col] = ci
        # Direct univariate delta: pc_total vs st_total & vs sk_pressure & vs neg_d_min
        sv_sk = valid[["pc_total", "st_total", "neg_d_min", "sk_pressure", tgt, "match_id"]].dropna()
        d_uni_stat = cluster_bootstrap_auc(
            sv_sk, sv_sk["pc_total"].to_numpy(), sv_sk["st_total"].to_numpy(),
            sv_sk[tgt].to_numpy(dtype=int), sv_sk["match_id"].to_numpy()
        )
        d_uni_sk = cluster_bootstrap_auc(
            sv_sk, sv_sk["pc_total"].to_numpy(), sv_sk["sk_pressure"].to_numpy(),
            sv_sk[tgt].to_numpy(dtype=int), sv_sk["match_id"].to_numpy()
        )
        print(
            f"  ZERO-ML UNI: pc_total={uni_res['pc_total']['auc']:.4f} "
            f"[{uni_res['pc_total']['ci_low']:.3f},{uni_res['pc_total']['ci_high']:.3f}] | "
            f"static={uni_res['st_total']['auc']:.4f} (Δ={d_uni_stat['delta']:+.4f} "
            f"[{d_uni_stat['delta_ci_low']:+.3f},{d_uni_stat['delta_ci_high']:+.3f}]) | "
            f"d_min={uni_res['neg_d_min']['auc']:.4f} | "
            f"sk_press={uni_res['sk_pressure']['auc']:.4f} (Δ={d_uni_sk['delta']:+.4f}) | "
            f"placebo={uni_res['pl_inb']['auc']:.4f}"
        )

        # 2. Context-adjusted LOMO (15-fold) + Dev-Trained -> 15-Holdout-Tested
        model_defs = {
            "ctx_only": ctx,
            "ctx_placebo": ctx + pl_all,
            "ctx_static_carry": ctx + stat_carry,
            "ctx_pc_carry": ctx + pc_carry,
            "ctx_base_po": base_po,
            "ctx_base_po_static": base_po + stat_all,
            "ctx_base_po_pc": base_po + pc_all,
            "ctx_sk_po": sk_po,
            "ctx_sk_po_pc": sk_po + pc_all,
        }
        # Align exact same non-null subset across all models for apples-to-apples pairing
        all_cols = sorted(set(c for cl in model_defs.values() for c in cl))
        dev_c = dev_df[all_cols + [tgt, "match_id"]].dropna()
        dev_c = dev_c[dev_c[tgt].isin([0, 1])]
        hold_c = hold_df[all_cols + [tgt, "match_id", "seen_active", "d_min"]].dropna()
        hold_c = hold_c[hold_c[tgt].isin([0, 1])].reset_index(drop=True)

        lomo_p = {}
        lomo_pm = {}
        d2h_p = {}
        for mname, cols in model_defs.items():
            lp, lpm, dp, _ = eval_lomo_and_dev2holdout(dev_c, hold_c, cols, tgt)
            lomo_p[mname] = lp
            lomo_pm[mname] = lpm
            d2h_p[mname] = dp

        y_c = hold_c[tgt].to_numpy(dtype=int)
        m_c = hold_c["match_id"].to_numpy()
        seen_m = hold_c["seen_active"].to_numpy(dtype=bool)
        act_m = (hold_c["d_min"] <= 8.0).to_numpy(dtype=bool)

        pairs = [
            ("pc_carry_vs_static_carry", "ctx_pc_carry", "ctx_static_carry"),
            ("base_po_pc_vs_base_po", "ctx_base_po_pc", "ctx_base_po"),
            ("base_po_pc_vs_base_po_static", "ctx_base_po_pc", "ctx_base_po_static"),
            ("sk_po_pc_vs_sk_po", "ctx_sk_po_pc", "ctx_sk_po"),
        ]
        pair_out = {}
        for pname, ma, mb in pairs:
            ci_lomo = cluster_bootstrap_auc(hold_c, lomo_p[ma], lomo_p[mb], y_c, m_c)
            ci_d2h = cluster_bootstrap_auc(hold_c, d2h_p[ma], d2h_p[mb], y_c, m_c)
            ci_seen = cluster_bootstrap_auc(hold_c[seen_m], lomo_p[ma][seen_m], lomo_p[mb][seen_m], y_c[seen_m], m_c[seen_m])
            ci_act = cluster_bootstrap_auc(hold_c[act_m], lomo_p[ma][act_m], lomo_p[mb][act_m], y_c[act_m], m_c[act_m])
            wins_lomo = sum(lomo_pm[ma][mid] > lomo_pm[mb][mid] for mid in lomo_pm[ma])
            # Dev->Holdout per-match wins
            wins_d2h = sum(
                roc_auc_score(y_c[m_c == mid], d2h_p[ma][m_c == mid])
                > roc_auc_score(y_c[m_c == mid], d2h_p[mb][m_c == mid])
                for mid in np.unique(m_c)
            )
            pair_out[pname] = {
                "lomo": ci_lomo,
                "lomo_wins_15": int(wins_lomo),
                "dev2hold": ci_d2h,
                "dev2hold_wins_15": int(wins_d2h),
                "seen_only_lomo": ci_seen,
                "active_press_8m_lomo": ci_act,
            }
            print(
                f"  {pname:28s}: LOMO {ci_lomo['baseline_auc']:.4f}->{ci_lomo['auc']:.4f} "
                f"(Δ={ci_lomo['delta']:+.4f} [{ci_lomo['delta_ci_low']:+.4f},{ci_lomo['delta_ci_high']:+.4f}], {wins_lomo}/15) | "
                f"Dev->Hold Δ={ci_d2h['delta']:+.4f} ({wins_d2h}/15) | "
                f"Seen-Only Δ={ci_seen['delta']:+.4f} | Active<=8m Δ={ci_act['delta']:+.4f}"
            )

        # Placebo LOMO
        ci_pl = cluster_bootstrap_auc(hold_c, lomo_p["ctx_placebo"], lomo_p["ctx_only"], y_c, m_c)
        print(
            f"  {'placebo_vs_ctx':28s}: LOMO {ci_pl['baseline_auc']:.4f}->{ci_pl['auc']:.4f} "
            f"(Δ={ci_pl['delta']:+.4f} [{ci_pl['delta_ci_low']:+.4f},{ci_pl['delta_ci_high']:+.4f}])"
        )

        results["targets_holdout"][tgt] = {
            "n_holdout": int(len(y_c)),
            "pos_rate": float(y_c.mean()),
            "univariate": uni_res,
            "uni_pc_vs_static": d_uni_stat,
            "uni_pc_vs_sk": d_uni_sk,
            "pairs": pair_out,
            "placebo_vs_ctx": ci_pl,
        }

        # Calibration curve across PressCone quintiles (zero ML!)
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
        labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
        vb = valid.copy()
        vb["bin"] = pd.cut(vb["pc_total"], bins=bins, labels=labels, include_lowest=True)
        cal = []
        for b in labels:
            g = vb[vb["bin"] == b]
            cal.append(
                {
                    "bin": b,
                    "n": int(len(g)),
                    "mean_pc": float(g["pc_total"].mean()),
                    "rate": float(g[tgt].mean()),
                }
            )
        results["calibration_curves_holdout"][tgt] = cal

    # Supporting defenders & touchline incremental test on 15-match holdout (active press d_min <= 8m)
    print("\n=== 15-MATCH HOLDOUT: 1ST PRESSER ONLY VS +SUPPORT +TOUCHLINE (d_min <= 8m) ===")
    pr_dev = dev_df[dev_df["d_min"] <= 8.0]
    pr_hold = hold_df[hold_df["d_min"] <= 8.0]
    for tgt in ["turnover_4s", "forced_bwd_pass", "forced_bwd_or_loss", "no_prog_escape_4s"]:
        cols1 = ctx + ["phi_1st"]
        cols2 = ctx + ["phi_1st", "phi_support", "phi_bnd"]
        lp1, pm1, dp1, hsub = eval_lomo_and_dev2holdout(pr_dev, pr_hold, cols1, tgt)
        lp2, pm2, dp2, _ = eval_lomo_and_dev2holdout(pr_dev, pr_hold, cols2, tgt)
        ci = cluster_bootstrap_auc(hsub, lp2, lp1, hsub[tgt].to_numpy(dtype=int), hsub["match_id"].to_numpy())
        wins = sum(pm2[m] > pm1[m] for m in pm1)
        results["support_incremental_holdout"][tgt] = {**ci, "wins_15": int(wins)}
        print(
            f"  {tgt:20s}: 1st={ci['baseline_auc']:.4f} -> +support+touchline={ci['auc']:.4f} "
            f"(Δ={ci['delta']:+.4f} [{ci['delta_ci_low']:+.4f},{ci['delta_ci_high']:+.4f}], {wins}/15)"
        )

    # Honest 20-match player ICC check
    icc_info = compute_player_icc(full_df)
    results["player_icc_20m"] = icc_info
    print(f"\n=== HONEST 20-MATCH PLAYER ICC CHECK ===\n  {icc_info}")

    # Top Figure 1 clip candidates
    all_clips.sort(key=lambda c: (c["forced_bwd_pass"] == 1, c["phi_2nd"] + c["phi_bnd"]), reverse=True)
    results["top_clip_candidates"] = all_clips[:20]
    print(f"\nFound {len(all_clips)} 100%-detected multi-defender + touchline trap clips. Top 8:")
    for c in all_clips[:8]:
        print(" ", c)

    (out_dir / "holdout_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved full 15-match holdout results to {out_dir / 'holdout_results.json'} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
