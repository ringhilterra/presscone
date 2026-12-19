"""Zero-ML 20-match evaluation for PressCone on official SkillCorner A-League open data.

Reproduces the exact validation numbers shown in the PressCone video and README:
  1. Matched medium-pressure test (SkillCorner pressure == medium, completed passes with a
     forward option): compares backpass rate when PressCone shows open room vs. tight traps.
  2. Average Shapley credit split (leading defender, supporting defenders, touchline) across
     tight presses.
  3. Full 20-match zero-ML sanity checks: closure-quintile dose-response, pure rank-order
     univariate AUROC (Mann-Whitney U, no scikit-learn) with match-clustered bootstrap CIs,
     circular-shift placebo check, and broadcast-camera visibility audit.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --recompute   # force rescoring from raw SkillCorner JSONL
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from presscone import PressConeConfig, press_cone
from presscone.data import extract_possession_snapshots, list_match_ids, load_match

FROZEN_CFG = PressConeConfig()
STATIC_CFG = PressConeConfig(capture_radius_m=1.3, reaction_delay_s=0.0, def_accel_mps2=0.0)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson binomial confidence interval."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def rank_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact univariate AUROC via average ranks (Mann-Whitney U), pure NumPy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy(dtype=np.float64)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cluster_bootstrap_auroc(
    df: pd.DataFrame, target_col: str, score_col: str, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Point AUROC and 95% match-clustered bootstrap CI."""
    sub = df.dropna(subset=[target_col, score_col])
    auc = rank_auroc(sub[target_col].to_numpy(), sub[score_col].to_numpy())
    rng = np.random.default_rng(seed)
    groups = [
        (g[target_col].to_numpy(dtype=np.int64), g[score_col].to_numpy(dtype=np.float64))
        for _, g in sub.groupby("match_id")
    ]
    n_m = len(groups)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_m, size=n_m)
        yb = np.concatenate([groups[i][0] for i in idx])
        sb = np.concatenate([groups[i][1] for i in idx])
        val = rank_auroc(yb, sb)
        if not np.isnan(val):
            boots.append(val)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"auroc": auc, "ci_low": float(lo), "ci_high": float(hi), "n": int(len(sub))}


def score_match(match_id: int) -> pd.DataFrame:
    """Score every pre-contact open-play reception in one SkillCorner match."""
    match = load_match(match_id)
    snaps = extract_possession_snapshots(match, eval_offset_frames=0, min_d_min=1.5)
    n_s = len(snaps)
    rows = []

    for idx, s in enumerate(snaps):
        cfg = PressConeConfig(
            **{**FROZEN_CFG.__dict__, "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"]}
        )
        s_cfg = PressConeConfig(
            **{**STATIC_CFG.__dict__, "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"]}
        )

        res = press_cone(
            s["carrier_xy"], s["carrier_v"], s["def_xy"], s["def_v"],
            passes_xy=s["passes_xy"], passes_xt=s["passes_xt"], config=cfg,
        )
        st = press_cone(
            s["carrier_xy"], s["carrier_v"], s["def_xy"], np.zeros_like(s["def_v"]),
            passes_xy=s["passes_xy"], passes_xt=s["passes_xt"], config=s_cfg,
        )

        # The validation placebo shifts defenders by 50 receptions within each match.
        s_pl = snaps[(idx + 50) % n_s]
        pl = press_cone(
            s["carrier_xy"], s["carrier_v"], s_pl["def_xy"], s_pl["def_v"], config=cfg
        )

        # Forward passing-option count & open-forward count
        p_xy = s["passes_xy"]
        if len(p_xy) > 0:
            fwd_po = (p_xy[:, 0] - s["carrier_xy"][0]) > 2.0
            n_fwd_po = int(fwd_po.sum())
            pc_open_fwd = int((fwd_po & (~res.pass_blocked_mask)).sum())
        else:
            n_fwd_po = 0
            pc_open_fwd = 0

        phi_d = res.shapley_defenders
        order = np.argsort(-phi_d) if len(phi_d) > 0 else np.zeros(0, dtype=int)
        phi_1st = float(phi_d[order[0]]) if len(order) >= 1 else 0.0
        phi_support = float(phi_d[order[1:]].sum()) if len(order) >= 2 else 0.0
        active_mask = phi_d > 0.01
        active_all_det = bool(np.all(s["def_det"][active_mask])) if active_mask.any() else True

        rows.append(
            {
                "match_id": match_id,
                "event_id": s["event_id"],
                "frame": s["frame"],
                "abs_y_c": abs(float(s["carrier_xy"][1])),
                "d_min": s["d_min"],
                "neg_d_min": -s["d_min"],
                "sk_pressure": s["sk_pressure"],
                "n_fwd_po": n_fwd_po,
                "pc_total": res.carry_closure_total,
                "pc_inb": res.carry_closure_inbounds,
                "pc_fwd": res.carry_closure_forward,
                "pc_open_fwd": pc_open_fwd,
                "phi_1st": phi_1st,
                "phi_support": phi_support,
                "phi_bnd": res.shapley_boundary,
                "st_total": st.carry_closure_total,
                "pl_inb": pl.carry_closure_inbounds,
                "seen_active": int(bool(s["carrier_detected"]) and active_all_det),
                "all10_det": int(s["all10_detected"]),
                "forced_bwd_pass": s["forced_bwd_pass"],
                "forced_bwd_or_loss": s["forced_bwd_or_loss"],
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Compute all zero-ML validation metrics from the 20-match scored DataFrame."""
    matches = sorted(int(m) for m in df["match_id"].unique())
    assert len(matches) == 20, f"Expected 20 matches, found {len(matches)}"

    # 1. Matched SkillCorner medium-pressure comparison (Video Scene 6)
    med = df[df["forced_bwd_pass"].isin([0, 1]) & (df["sk_pressure"] == 2) & (df["n_fwd_po"] > 0)]
    room = med[(med["pc_total"] <= 0.2) & (med["pc_open_fwd"] > 0)]
    limited = med[(med["pc_total"] > 0.8) & (med["pc_open_fwd"] == 0)]

    def _group_stats(g: pd.DataFrame) -> dict:
        k = int(g["forced_bwd_pass"].sum())
        n = int(len(g))
        lo, hi = wilson_ci(k, n)
        return {
            "backpasses": k,
            "completed": n,
            "rate": k / n,
            "ci_low": lo,
            "ci_high": hi,
            "n_matches": int(g["match_id"].nunique()),
        }

    room_s = _group_stats(room)
    lim_s = _group_stats(limited)

    # 2. Average Shapley credit split on those tight-press situations (Video Scene 6B)
    credit = limited[["phi_1st", "phi_support", "phi_bnd"]].div(limited["pc_total"], axis=0)
    credit_mean = {k: float(v) for k, v in credit.mean().items()}
    credit_mean["support_plus_touchline"] = credit_mean["phi_support"] + credit_mean["phi_bnd"]

    # 3. Closure-quintile dose-response across all completed passes
    bins = [-0.01, 0.2, 0.4, 0.6, 0.8, 1.01]
    labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    comp = df[df["forced_bwd_pass"].isin([0, 1])].copy()
    comp["bin"] = pd.cut(comp["pc_total"], bins=bins, labels=labels)
    dose = []
    for lbl in labels:
        g = comp[comp["bin"] == lbl]
        k, n = int(g["forced_bwd_pass"].sum()), int(len(g))
        lo, hi = wilson_ci(k, n)
        dose.append({"bin": lbl, "backpasses": k, "n": n, "rate": k / n, "ci_low": lo, "ci_high": hi})

    # 4. Zero-ML univariate rank AUROC vs. baselines + circular-shift placebo
    auroc_bwd = {
        "presscone": cluster_bootstrap_auroc(comp, "forced_bwd_pass", "pc_total"),
        "nearest_dist": cluster_bootstrap_auroc(comp, "forced_bwd_pass", "neg_d_min"),
        "skillcorner_pressure": cluster_bootstrap_auroc(comp, "forced_bwd_pass", "sk_pressure"),
        "static_disks": cluster_bootstrap_auroc(comp, "forced_bwd_pass", "st_total"),
        "placebo_defenders": cluster_bootstrap_auroc(comp, "forced_bwd_pass", "pl_inb"),
    }

    # 5. Broadcast camera visibility audit
    fov = {
        "seen_active_contributors": float(df["seen_active"].mean()),
        "all10_outfield_detected": float(df["all10_det"].mean()),
    }

    return {
        "n_matches": len(matches),
        "n_possessions": int(len(df)),
        "n_completed_passes": int(len(comp)),
        "medium_pressure_comparison": {
            "room": room_s,
            "limited": lim_s,
            "relative_risk": lim_s["rate"] / room_s["rate"],
            "abs_diff_pp": 100.0 * (lim_s["rate"] - room_s["rate"]),
        },
        "tight_press_credit_split": credit_mean,
        "dose_response_backpass": dose,
        "univariate_auroc_backpass": auroc_bwd,
        "broadcast_fov": fov,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-ML 20-match PressCone evaluation.")
    parser.add_argument("--recompute", action="store_true", help="Rescore all 20 matches from raw SkillCorner files.")
    args = parser.parse_args()

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "scored_20m.parquet"

    if parquet_path.exists() and not args.recompute:
        print(f"Using cached {parquet_path} (pass --recompute to rescore from raw JSONL).")
        df = pd.read_parquet(parquet_path)
    else:
        t0 = time.perf_counter()
        match_ids = list_match_ids()
        frames = []
        for i, mid in enumerate(match_ids, 1):
            print(f"[{i:2d}/{len(match_ids)}] Scoring match {mid}...", flush=True)
            frames.append(score_match(mid))
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(parquet_path, index=False)
        print(f"Scored {len(df):,} receptions across {len(match_ids)} matches in {time.perf_counter() - t0:.1f}s")

    results = summarize(df)
    out_json = out_dir / "evaluation_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")

    mp = results["medium_pressure_comparison"]
    cr = results["tight_press_credit_split"]
    au = results["univariate_auroc_backpass"]
    fov = results["broadcast_fov"]

    print("\n=== PressCone 20-Match Zero-ML Evaluation ===")
    print(f"Matched Medium Pressure ({mp['room']['completed'] + mp['limited']['completed']} completed passes, 20/20 matches):")
    print(f"  Room to carry + open fwd pass : {100*mp['room']['rate']:5.1f}% ({mp['room']['backpasses']}/{mp['room']['completed']})")
    print(f"  Little room + fwd blocked     : {100*mp['limited']['rate']:5.1f}% ({mp['limited']['backpasses']}/{mp['limited']['completed']})")
    print(f"  Lift under same pressure flag : {mp['relative_risk']:.2f}x ({mp['abs_diff_pp']:+.1f} pp)")
    print("Credit Split on Tight Presses (average share of closed carries):")
    print(f"  Leading defender  : {100*cr['phi_1st']:5.1f}%")
    print(f"  Supporting def.   : {100*cr['phi_support']:5.1f}%")
    print(f"  Touchline         : {100*cr['phi_bnd']:5.1f}%  (Support + Touchline = {100*cr['support_plus_touchline']:.1f}%)")
    print("Univariate Zero-ML Rank AUROC (forced backward pass, all 20 matches):")
    for name, info in au.items():
        print(f"  {name:22s}: {info['auroc']:.3f}  [{info['ci_low']:.3f}, {info['ci_high']:.3f}]")
    print(f"Broadcast FOV: active contributors detected = {100*fov['seen_active_contributors']:.1f}% vs all-10 outfield = {100*fov['all10_outfield_detected']:.1f}%")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
