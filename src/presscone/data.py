"""Strictly causal SkillCorner tracking & event loader for PressCone."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TRACKING_FPS = 10.0

OPENDATA_BASE = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
OPENDATA_MEDIA = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"

# Deterministic 5-match dev / 15-match holdout split (every 4th sorted match ID).
DEV_MATCH_IDS = [1874553, 1927964, 1996435, 2007448, 2013725]

OPEN_PLAY_STARTS = {
    "pass_reception",
    "pass_interception",
    "recovery",
    "keep_possession",
}


@dataclass
class MatchData:
    match_id: int
    pitch_length: float
    pitch_width: float
    home_team_id: int
    away_team_id: int
    gk_ids: set[int]
    # Fast frame-indexed tracking lookup: frame -> dict of arrays
    frame_index: Dict[int, Dict[str, np.ndarray]]
    # Frame-level possession team id: (period, frame) -> possession_team_id
    frame_poss_team: Dict[Tuple[int, int], int]
    # Frame-level ball position (raw x, y): (period, frame) -> (x, y)
    frame_ball_xy: Dict[Tuple[int, int], Tuple[float, float]]
    events: pd.DataFrame


def compute_causal_velocities(df: pd.DataFrame, fps: float = TRACKING_FPS) -> pd.DataFrame:
    """Compute strictly past-only trailing velocities (never uses t+1)."""
    df = df.sort_values(["period", "player_id", "frame"], ignore_index=True)
    same_1 = (
        df["frame"].diff(1).eq(1)
        & df["period"].diff(1).eq(0)
        & df["player_id"].diff(1).eq(0)
    )
    same_2 = same_1 & same_1.shift(1, fill_value=False)
    same_3 = same_2 & same_1.shift(2, fill_value=False)

    for col in ("x", "y"):
        v3 = df[col].diff(3) * (fps / 3.0)
        v2 = df[col].diff(2) * (fps / 2.0)
        v1 = df[col].diff(1) * fps
        v = np.where(same_3, v3, np.where(same_2, v2, np.where(same_1, v1, 0.0)))
        # Clamp extreme tracking glitches above 12 m/s
        df["v" + col + "_causal"] = np.clip(v, -12.0, 12.0).astype(np.float32)
    return df


def _load_tracking_jsonl(jsonl_path: Path, meta: dict) -> pd.DataFrame:
    """Parse raw SkillCorner tracking_extrapolated.jsonl cleanly for fresh-clone repro."""
    pid_to_team = {int(p["id"]): int(p["team_id"]) for p in meta.get("players", [])}
    home_id = int(meta["home_team"]["id"])
    away_id = int(meta["away_team"]["id"])
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            period = rec.get("period")
            if period is None:
                continue
            frame = int(rec["frame"])
            poss = rec.get("possession") or {}
            grp = poss.get("group")
            poss_tid = home_id if grp == "home team" else (away_id if grp == "away team" else -1)

            ball = rec.get("ball_data") or {}
            if ball.get("x") is not None and ball.get("y") is not None:
                rows.append(
                    (
                        frame,
                        int(period),
                        -1,
                        -1,
                        True,
                        bool(ball.get("is_detected", False)),
                        float(ball["x"]),
                        float(ball["y"]),
                        poss_tid,
                    )
                )
            for pl in rec.get("player_data") or []:
                if pl.get("x") is None or pl.get("y") is None:
                    continue
                pid = int(pl["player_id"])
                rows.append(
                    (
                        frame,
                        int(period),
                        pid,
                        pid_to_team.get(pid, -1),
                        False,
                        bool(pl.get("is_detected", False)),
                        float(pl["x"]),
                        float(pl["y"]),
                        poss_tid,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "frame",
            "period",
            "player_id",
            "team_id",
            "is_ball",
            "is_detected",
            "x",
            "y",
            "possession_team_id",
        ],
    )


def resolve_cup_dir(cup_dir: Optional[str | Path] = None) -> Path:
    """Resolve SkillCorner dataset directory from arg, PRESSCONE_DATA_DIR, or ./data/cup."""
    if cup_dir is not None:
        return Path(cup_dir)
    env = os.environ.get("PRESSCONE_DATA_DIR")
    if env:
        return Path(env)
    return Path("data/cup")


def _fetch_file(url: str, dest: Path) -> Path:
    """Download one official SkillCorner open-data file if not already cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "presscone/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def list_match_ids(
    cup_dir: Optional[str | Path] = None,
    auto_download: bool = True,
) -> List[int]:
    """Return sorted official SkillCorner open-data match IDs (fetching matches.json if needed)."""
    root = resolve_cup_dir(cup_dir)
    matches_path = root / "matches.json"
    if auto_download and not matches_path.exists():
        _fetch_file(f"{OPENDATA_BASE}/matches.json", matches_path)
    matches = json.loads(matches_path.read_text())
    return sorted(int(m["id"]) for m in matches)


def ensure_match_files(match_id: int, cup_dir: Optional[str | Path] = None) -> Path:
    """Ensure match JSON, dynamic events CSV, and tracking JSONL exist locally for one match."""
    root = resolve_cup_dir(cup_dir)
    mdir = root / "matches" / str(match_id)
    _fetch_file(f"{OPENDATA_BASE}/matches/{match_id}/{match_id}_match.json", mdir / f"{match_id}_match.json")
    _fetch_file(
        f"{OPENDATA_BASE}/matches/{match_id}/{match_id}_dynamic_events.csv",
        mdir / f"{match_id}_dynamic_events.csv",
    )
    # Tracking files are Git-LFS tracked on SkillCorner/opendata; media endpoint streams raw JSONL.
    _fetch_file(
        f"{OPENDATA_MEDIA}/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl",
        mdir / f"{match_id}_tracking_extrapolated.jsonl",
    )
    return mdir


def load_match(
    match_id: int,
    cup_dir: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = None,
    auto_download: bool = True,
) -> MatchData:
    """Load one SkillCorner match with strictly causal trailing velocities.

    When ``auto_download=True`` (default), missing files are fetched directly from
    official ``SkillCorner/opendata`` and cached under ``cup_dir``.
    """
    cup_root = resolve_cup_dir(cup_dir)
    if auto_download:
        ensure_match_files(match_id, cup_root)
    cache_root = Path(cache_dir) if cache_dir is not None else Path("data/cache")
    meta = json.loads((cup_root / "matches" / str(match_id) / f"{match_id}_match.json").read_text())
    pitch_length = float(meta.get("pitch_length", 105.0))
    pitch_width = float(meta.get("pitch_width", 68.0))
    home_team_id = int(meta["home_team"]["id"])
    away_team_id = int(meta["away_team"]["id"])

    gk_ids = {
        int(p["id"])
        for p in meta.get("players", [])
        if (p.get("player_role") or {}).get("acronym") == "GK"
    }

    events = pd.read_csv(
        cup_root / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv",
        low_memory=False,
    )

    tr_path = cache_root / "tracking" / f"{match_id}.parquet"
    if tr_path.exists():
        tr = pd.read_parquet(
            tr_path,
            columns=[
                "frame",
                "period",
                "player_id",
                "team_id",
                "is_ball",
                "is_detected",
                "x",
                "y",
                "possession_team_id",
            ],
        )
    else:
        tr = _load_tracking_jsonl(
            cup_root / "matches" / str(match_id) / f"{match_id}_tracking_extrapolated.jsonl",
            meta,
        )

    # Match the original tracking cache precision before differencing coordinates.
    # Small velocity differences can change which grid points are reachable.
    tr = tr.astype({"x": np.float32, "y": np.float32})

    # Extract ball positions & frame possession team before filtering players
    ball_df = tr[tr["is_ball"]].drop_duplicates(["period", "frame"])
    frame_poss_team = {
        (int(p), int(f)): int(t)
        for p, f, t in zip(
            ball_df["period"].to_numpy(),
            ball_df["frame"].to_numpy(),
            ball_df["possession_team_id"].to_numpy(),
        )
    }
    frame_ball_xy = {
        (int(p), int(f)): (float(x), float(y))
        for p, f, x, y in zip(
            ball_df["period"].to_numpy(),
            ball_df["frame"].to_numpy(),
            ball_df["x"].to_numpy(),
            ball_df["y"].to_numpy(),
        )
    }

    players_tr = tr[~tr["is_ball"]].copy()
    players_tr = compute_causal_velocities(players_tr)

    # Index players by frame for O(1) snapshot retrieval
    players_tr = players_tr.sort_values("frame", kind="mergesort")
    frames = players_tr["frame"].to_numpy()
    pids = players_tr["player_id"].to_numpy()
    tids = players_tr["team_id"].to_numpy()
    xs = players_tr["x"].to_numpy(dtype=np.float64)
    ys = players_tr["y"].to_numpy(dtype=np.float64)
    vxs = players_tr["vx_causal"].to_numpy(dtype=np.float64)
    vys = players_tr["vy_causal"].to_numpy(dtype=np.float64)
    dets = players_tr["is_detected"].to_numpy(dtype=bool)

    uniq_frames, start_idx = np.unique(frames, return_index=True)
    end_idx = np.append(start_idx[1:], len(frames))
    frame_index: Dict[int, Dict[str, np.ndarray]] = {}
    for f, s, e in zip(uniq_frames, start_idx, end_idx):
        frame_index[int(f)] = {
            "player_id": pids[s:e],
            "team_id": tids[s:e],
            "x": xs[s:e],
            "y": ys[s:e],
            "vx": vxs[s:e],
            "vy": vys[s:e],
            "is_detected": dets[s:e],
        }

    return MatchData(
        match_id=match_id,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        gk_ids=gk_ids,
        frame_index=frame_index,
        frame_poss_team=frame_poss_team,
        frame_ball_xy=frame_ball_xy,
        events=events,
    )


def extract_possession_snapshots(
    match: MatchData,
    eval_offset_frames: int = 0,
    min_d_min: float = 1.5,
) -> List[dict]:
    """Extract strictly causal snapshots & fixed-window outcomes for open-play possessions."""
    ev = match.events
    pp = ev[
        (ev["event_type"] == "player_possession")
        & (ev["player_position"] != "GK")
        & (ev["start_type"].isin(OPEN_PLAY_STARTS))
    ].copy()

    # Index passing options by associated player possession event id
    po = ev[ev["event_type"] == "passing_option"].copy()
    po_by_pp: Dict[str, pd.DataFrame] = {
        str(k): g for k, g in po.groupby("associated_player_possession_event_id")
    }

    # Index on-ball engagements by associated player possession event id
    obe = ev[ev["event_type"] == "on_ball_engagement"].copy()
    obe_by_pp: Dict[str, pd.DataFrame] = {
        str(k): g for k, g in obe.groupby("associated_player_possession_event_id")
    }

    pressure_map = {
        "no_pressure": 0.0,
        "low_pressure": 1.0,
        "medium_pressure": 2.0,
        "high_pressure": 3.0,
        "very_high_pressure": 4.0,
    }

    snapshots: List[dict] = []
    for row in pp.itertuples(index=False):
        f_start = int(row.frame_start)
        f_end = int(row.frame_end)
        f_eval = f_start + eval_offset_frames
        if eval_offset_frames > 0 and f_eval > f_end:
            continue
        snap = match.frame_index.get(f_eval)
        if snap is None:
            continue

        carrier_id = int(row.player_id)
        att_team = int(row.team_id)
        def_team = match.away_team_id if att_team == match.home_team_id else match.home_team_id
        period = int(row.period)
        sign = 1.0 if row.attacking_side == "left_to_right" else -1.0

        pids = snap["player_id"]
        c_idx = np.where(pids == carrier_id)[0]
        if len(c_idx) == 0:
            continue
        ci = int(c_idx[0])

        c_xy = np.array([snap["x"][ci] * sign, snap["y"][ci] * sign], dtype=np.float64)
        c_v = np.array([snap["vx"][ci] * sign, snap["vy"][ci] * sign], dtype=np.float64)
        c_det = bool(snap["is_detected"][ci])

        # Outfield defenders
        is_def = (snap["team_id"] == def_team) & np.array(
            [int(p) not in match.gk_ids for p in pids], dtype=bool
        )
        if not is_def.any():
            continue

        def_ids = pids[is_def]
        def_xy = np.stack([snap["x"][is_def] * sign, snap["y"][is_def] * sign], axis=1)
        def_v = np.stack([snap["vx"][is_def] * sign, snap["vy"][is_def] * sign], axis=1)
        def_det = snap["is_detected"][is_def]

        dists = np.hypot(def_xy[:, 0] - c_xy[0], def_xy[:, 1] - c_xy[1])
        d_min = float(dists.min())
        if d_min <= min_d_min:
            continue

        # Nearest defender closing speed toward carrier (positive = closing)
        near_i = int(np.argmin(dists))
        unit_to_c = (c_xy - def_xy[near_i]) / max(dists[near_i], 1e-6)
        v_close_near = float(np.dot(def_v[near_i] - c_v, unit_to_c))

        # Candidate passing options active at f_eval
        passes_xy_list = []
        passes_v_list = []
        passes_xt_list = []
        passes_det_list = []
        po_df = po_by_pp.get(str(row.event_id))
        if po_df is not None:
            if eval_offset_frames == 0:
                po_active = po_df[po_df["passing_option_at_player_possession_start"] == True]
            else:
                po_active = po_df[
                    (po_df["frame_start"] <= f_eval) & (po_df["frame_end"] >= f_eval)
                ]
            for pr in po_active.itertuples(index=False):
                rid = int(pr.player_id)
                r_idx = np.where(pids == rid)[0]
                if len(r_idx) == 0:
                    continue
                ri = int(r_idx[0])
                passes_xy_list.append([snap["x"][ri] * sign, snap["y"][ri] * sign])
                passes_v_list.append([snap["vx"][ri] * sign, snap["vy"][ri] * sign])
                xt_val = float(pr.xthreat) if pd.notna(pr.xthreat) else 0.0
                passes_xt_list.append(max(xt_val, 0.001))
                passes_det_list.append(bool(snap["is_detected"][ri]))

        passes_xy = (
            np.array(passes_xy_list, dtype=np.float64)
            if passes_xy_list
            else np.zeros((0, 2), dtype=np.float64)
        )
        passes_v = (
            np.array(passes_v_list, dtype=np.float64)
            if passes_v_list
            else np.zeros((0, 2), dtype=np.float64)
        )
        passes_xt = np.array(passes_xt_list, dtype=np.float64)

        # SkillCorner engagement context strictly at f_eval
        obe_df = obe_by_pp.get(str(row.event_id))
        n_eng_active = 0
        is_pressing_active = 0
        obe_force_bwd = False
        if obe_df is not None:
            active_obe = obe_df[(obe_df["frame_start"] <= f_eval) & (obe_df["frame_end"] >= f_eval)]
            n_eng_active = int(len(active_obe))
            is_pressing_active = int((active_obe["event_subtype"] == "pressing").any())
            obe_force_bwd = bool(obe_df["force_backward"].astype("boolean").fillna(False).any())

        # ---- Fixed-window, turnover-safe outcomes (strictly after f_eval) ----
        # 1. Regain / turnover within +4.0s (40 frames) without an attacking shot
        end_type = str(row.end_type) if pd.notna(row.end_type) else ""
        pass_outcome = str(row.pass_outcome) if pd.notna(row.pass_outcome) else ""
        pass_dir = str(row.pass_direction) if pd.notna(row.pass_direction) else ""

        immediate_loss = (
            (end_type == "possession_loss")
            or (pass_outcome == "unsuccessful")
            or (end_type == "clearance")
        )
        immediate_shot = end_type == "shot"
        immediate_foul = end_type == "foul_suffered"

        # Check tracking possession_team_id over (f_eval, f_eval + 40]
        def_streak = 0
        def_regain_4s = False
        max_ball_x_att = c_xy[0]
        for ff in range(f_eval + 1, f_eval + 41):
            pt = match.frame_poss_team.get((period, ff))
            if pt == def_team:
                def_streak += 1
                if def_streak >= 3:
                    def_regain_4s = True
                    break
            elif pt == att_team:
                def_streak = 0
                bxy = match.frame_ball_xy.get((period, ff))
                if bxy is not None:
                    bx_att = bxy[0] * sign
                    if bx_att > max_ball_x_att:
                        max_ball_x_att = bx_att

        # Turnover within 4s (excluding shots & fouls suffered on this possession)
        turnover_4s = int(
            (not immediate_shot)
            and (not immediate_foul)
            and (def_regain_4s or (immediate_loss and (f_end - f_eval) <= 40))
        )

        # Controlled progressive escape within 4s:
        # No turnover within 4s AND (completed forward pass OR ball advances >= +5m while in possession)
        prog_pass = (pass_outcome == "successful") and (pass_dir == "forward")
        prog_carry_or_team = (max_ball_x_att - c_xy[0]) >= 5.0
        no_prog_escape_4s = int(
            turnover_4s == 1 or (not prog_pass and not prog_carry_or_team and not immediate_shot)
        )

        # Immediate forced backward or loss (for possessions ending in pass or loss/clearance)
        valid_imm = end_type in {"pass", "possession_loss", "clearance", "shot"}
        forced_bwd_or_loss = (
            int(immediate_loss or (pass_outcome == "successful" and pass_dir == "backward"))
            if valid_imm
            else -1
        )
        # Pure backward pass among completed passes
        forced_bwd_pass = (
            int(pass_dir == "backward")
            if (pass_outcome == "successful" and pass_dir != "")
            else -1
        )

        # Completed line-breaking pass conceded
        lb_any = bool(
            (row.first_line_break is True)
            or (row.second_last_line_break is True)
            or (row.last_line_break is True)
        )
        line_break_conceded = int(pass_outcome == "successful" and lb_any)

        snapshots.append(
            {
                "match_id": match.match_id,
                "event_id": str(row.event_id),
                "period": period,
                "frame": f_eval,
                "pitch_length": match.pitch_length,
                "pitch_width": match.pitch_width,
                "carrier_xy": c_xy,
                "carrier_v": c_v,
                "carrier_speed": float(np.hypot(c_v[0], c_v[1])),
                "carrier_detected": c_det,
                "def_ids": def_ids,
                "def_xy": def_xy,
                "def_v": def_v,
                "def_det": def_det,
                "passes_xy": passes_xy,
                "passes_v": passes_v,
                "passes_xt": passes_xt,
                # Baselines
                "d_min": d_min,
                "v_close_near": v_close_near,
                "n_def_5m": int((dists <= 5.0).sum()),
                "n_def_10m": int((dists <= 10.0).sum()),
                "sk_pressure": pressure_map.get(str(row.overall_pressure_start), np.nan),
                "sk_n_po_start": float(row.n_passing_options_at_start)
                if pd.notna(row.n_passing_options_at_start)
                else 0.0,
                "sk_n_po_ahead": float(row.n_passing_options_ahead_at_start)
                if pd.notna(row.n_passing_options_ahead_at_start)
                else 0.0,
                "sk_n_eng_active": float(n_eng_active),
                "sk_is_pressing": float(is_pressing_active),
                # Targets
                "turnover_4s": turnover_4s,
                "no_prog_escape_4s": no_prog_escape_4s,
                "forced_bwd_or_loss": forced_bwd_or_loss,
                "forced_bwd_pass": forced_bwd_pass,
                "obe_force_bwd": int(obe_force_bwd),
                "line_break_conceded": line_break_conceded,
                "all10_detected": bool(def_det.all() and len(def_det) >= 10),
            }
        )

    return snapshots
