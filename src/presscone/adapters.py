"""Drop-in tracking-data adapters for PressCone (kloppy, SkillCorner, tidy DataFrames).

Zero extra mandatory dependencies: the ``kloppy`` adapter duck-types ``TrackingDataset``
objects directly so PressCone stays lightweight while integrating cleanly into existing
football analytics pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .core import PressConeConfig, PressConeResult, press_cone
from .metrics import attribute_press_credit, press_cone_event_features


@dataclass
class FrameInput:
    """Standardized single-frame kinematics oriented with the carrier attacking toward +x."""

    carrier_id: Any
    carrier_name: str
    carrier_xy: np.ndarray  # (2,)
    carrier_v: np.ndarray  # (2,)
    def_ids: list[Any]
    def_labels: list[str]
    def_xy: np.ndarray  # (N_def, 2)
    def_v: np.ndarray  # (N_def, 2)
    def_det: np.ndarray  # (N_def,) bool
    passes_xy: Optional[np.ndarray] = None  # (K, 2)
    passes_v: Optional[np.ndarray] = None  # (K, 2)
    passes_xt: Optional[np.ndarray] = None  # (K,)
    pass_labels: list[str] = field(default_factory=list)
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    frame_id: Optional[int] = None
    source: str = "generic"


@dataclass
class PressConeFrameResult:
    """Evaluated single tracking frame bundling kinematics, PressConeResult, and helpers."""

    frame: FrameInput
    result: PressConeResult
    config: PressConeConfig

    def summary(self) -> Dict[str, Any]:
        """Return a flat SkillCorner/dynamic-event-ready feature dictionary."""
        feats = press_cone_event_features(self.result, def_ids=self.frame.def_ids)
        feats["frame_id"] = self.frame.frame_id
        feats["carrier_id"] = self.frame.carrier_id
        feats["carrier_name"] = self.frame.carrier_name
        feats["source"] = self.frame.source
        return feats

    def credit_table(self, min_shapley: float = 0.0, include_boundary: bool = True) -> pd.DataFrame:
        """Return a tidy DataFrame ranking every agent by exact Shapley carry credit."""
        res = self.result
        rows = []
        order = np.argsort(-res.shapley_defenders)
        for rank, idx in enumerate(order, start=1):
            phi = float(res.shapley_defenders[idx])
            p_phi = float(res.pass_shapley_defenders[idx]) if idx < len(res.pass_shapley_defenders) else 0.0
            if phi < min_shapley and p_phi < min_shapley:
                continue
            if rank == 1 and phi > 0:
                role = "1st Presser"
            elif phi > 0:
                role = "Support"
            elif p_phi > 0:
                role = "Pass Cover"
            else:
                role = "Inactive"
            rows.append(
                {
                    "agent_id": self.frame.def_ids[idx],
                    "agent": self.frame.def_labels[idx],
                    "role": role,
                    "shapley_carry": phi,
                    "unique_lock": float(res.unique_defenders[idx]),
                    "shared_cover": float(res.shared_defenders[idx]),
                    "shapley_inbounds": float(res.shapley_inbounds_defenders[idx]),
                    "pass_shapley": p_phi,
                    "is_detected": bool(self.frame.def_det[idx]),
                }
            )
        if include_boundary and self.config.include_boundary:
            rows.append(
                {
                    "agent_id": "touchline",
                    "agent": "Touchline (11th Def)",
                    "role": "Boundary",
                    "shapley_carry": float(res.shapley_boundary),
                    "unique_lock": float(res.unique_boundary),
                    "shared_cover": float(res.shared_boundary),
                    "shapley_inbounds": 0.0,
                    "pass_shapley": 0.0,
                    "is_detected": True,
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("shapley_carry", ascending=False, ignore_index=True)
        return df

    def attribute_outcome(
        self, outcome_value: float = 1.0, pass_weight: float = 0.0, include_boundary: bool = False
    ) -> Dict[Any, float]:
        """Distribute an outcome value (e.g., regain or forced backward pass) across agents."""
        return attribute_press_credit(
            self.result,
            def_ids=self.frame.def_labels,
            outcome_value=outcome_value,
            pass_weight=pass_weight,
            include_boundary=include_boundary,
        )

    def print_summary(self, min_shapley: float = 0.005) -> None:
        """Print a readable single-frame summary of closure, pass lanes, and Shapley splits."""
        res = self.result
        feats = self.summary()
        header = f"PressCone Frame Summary ({self.frame.source}"
        if self.frame.frame_id is not None:
            header += f", frame={self.frame.frame_id}"
        header += f") — Carrier: {self.frame.carrier_name}"
        print(header)
        print("-" * len(header))
        print(
            f"  Carry Closure Total : {100 * res.carry_closure_total:5.1f}%  "
            f"(Forward: {100 * res.carry_closure_forward:5.1f}% | "
            f"In-Bounds Def Only: {100 * res.carry_closure_inbounds:5.1f}%)"
        )
        print(
            f"  Nearest Defender    : {res.d_min:5.2f} m  |  "
            f"Active Defenders: {feats['n_active_defenders']}  |  "
            f"Complementarity: {100 * feats['complementarity_ratio']:5.1f}%"
        )
        if res.n_pass_options > 0:
            blocked = int(res.pass_blocked_mask.sum())
            print(
                f"  Pass Rays Blocked   : {blocked}/{res.n_pass_options} "
                f"({100 * res.pass_closure_unweighted:5.1f}% unweighted)"
            )
        print("\n  Exact Shapley Attribution (sums to Total Carry Closure):")
        tbl = self.credit_table(min_shapley=min_shapley, include_boundary=True)
        for row in tbl.itertuples(index=False):
            pass_str = f" | Pass: {100 * row.pass_shapley:4.1f}%" if res.n_pass_options > 0 else ""
            print(
                f"    {row.agent:<22s} [{row.role:<11s}] "
                f"Total={100 * row.shapley_carry:5.1f}% "
                f"(Alone={100 * row.unique_lock:5.1f}%, Shared={100 * row.shared_cover:5.1f}%)"
                f"{pass_str}"
            )
        check = float(res.shapley_defenders.sum() + res.shapley_boundary)
        print(f"  Efficiency Check    : sum(phi)={check:.6f} == total={res.carry_closure_total:.6f}")

    def plot(
        self,
        match_subtitle: str = "",
        outcome_note: str = "",
        save_path: Optional[str] = None,
    ):
        """Render the 3-panel PressCone diagnostic (Pitch | Escape Dial | Exact Shapley)."""
        from .viz import plot_presscone_hero

        subtitle = match_subtitle or f"{self.frame.source} · frame {self.frame.frame_id}"
        return plot_presscone_hero(
            carrier_xy=self.frame.carrier_xy,
            carrier_v=self.frame.carrier_v,
            def_xy=self.frame.def_xy,
            def_v=self.frame.def_v,
            def_det=self.frame.def_det,
            def_labels=self.frame.def_labels,
            res=self.result,
            cfg=self.config,
            passes_xy=self.frame.passes_xy,
            pass_labels=self.frame.pass_labels or None,
            carrier_name=self.frame.carrier_name,
            match_subtitle=subtitle,
            outcome_note=outcome_note,
            save_path=save_path,
        )

    def plot_raw_frame(self, title: str = "", save_path: Optional[str] = None):
        """Render the raw tracking snapshot before PressCone cones/Shapley are applied."""
        from .viz import plot_tracking_frame

        return plot_tracking_frame(
            carrier_xy=self.frame.carrier_xy,
            carrier_v=self.frame.carrier_v,
            def_xy=self.frame.def_xy,
            def_v=self.frame.def_v,
            def_labels=self.frame.def_labels,
            passes_xy=self.frame.passes_xy,
            pass_labels=self.frame.pass_labels or None,
            carrier_name=self.frame.carrier_name,
            pitch_length=self.frame.pitch_length,
            pitch_width=self.frame.pitch_width,
            title=title or f"Raw Tracking Frame ({self.frame.source}, frame {self.frame.frame_id})",
            save_path=save_path,
        )


def _with_pitch_dims(
    config: Optional[PressConeConfig], pitch_length: float, pitch_width: float
) -> PressConeConfig:
    base = config or PressConeConfig()
    return PressConeConfig(
        **{
            **base.__dict__,
            "pitch_length": float(pitch_length),
            "pitch_width": float(pitch_width),
        }
    )


def evaluate_frame_input(
    frame_input: FrameInput,
    config: Optional[PressConeConfig] = None,
) -> PressConeFrameResult:
    """Run ``press_cone`` on a standardized :class:`FrameInput`."""
    cfg = _with_pitch_dims(config, frame_input.pitch_length, frame_input.pitch_width)
    res = press_cone(
        carrier_xy=frame_input.carrier_xy,
        carrier_v=frame_input.carrier_v,
        def_xy=frame_input.def_xy,
        def_v=frame_input.def_v,
        passes_xy=frame_input.passes_xy,
        passes_xt=frame_input.passes_xt,
        passes_v=frame_input.passes_v,
        config=cfg,
    )
    return PressConeFrameResult(frame=frame_input, result=res, config=cfg)


def _attack_sign(attacking_direction: float | str) -> float:
    if isinstance(attacking_direction, str):
        low = attacking_direction.strip().lower()
        if low in {"left_to_right", "ltr", "+x", "right", "1", "+1"}:
            return 1.0
        if low in {"right_to_left", "rtl", "-x", "left", "-1"}:
            return -1.0
        raise ValueError(f"Unknown attacking_direction string: {attacking_direction!r}")
    return 1.0 if float(attacking_direction) >= 0 else -1.0


def _clamp_velocity(vx: float, vy: float, max_speed: float = 12.0) -> Tuple[float, float]:
    return (
        float(np.clip(vx, -max_speed, max_speed)),
        float(np.clip(vy, -max_speed, max_speed)),
    )


# ---------------------------------------------------------------------------
# 1. kloppy adapter
# ---------------------------------------------------------------------------


def _kloppy_extract_coords_map(frame: Any) -> Dict[Any, Tuple[float, float]]:
    """Extract {player_obj: (x, y)} from a kloppy Frame (supports players_data & players_coordinates)."""
    out: Dict[Any, Tuple[float, float]] = {}
    players_data = getattr(frame, "players_data", None)
    if players_data:
        for player, pdata in players_data.items():
            coords = getattr(pdata, "coordinates", pdata)
            if coords is None:
                continue
            x = getattr(coords, "x", None)
            y = getattr(coords, "y", None)
            if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                out[player] = (float(x), float(y))
        return out

    players_coords = getattr(frame, "players_coordinates", None)
    if players_coords:
        for player, coords in players_coords.items():
            if coords is None:
                continue
            x = getattr(coords, "x", None)
            y = getattr(coords, "y", None)
            if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                out[player] = (float(x), float(y))
    return out


def _kloppy_pitch_transform(dataset: Any) -> Tuple[float, float, float, float, float, float]:
    """Return (pitch_length, pitch_width, x_min, x_max, y_min, y_max) from kloppy metadata."""
    meta = getattr(dataset, "metadata", None)
    pdim = getattr(meta, "pitch_dimensions", None) if meta is not None else None
    pitch_length = float(getattr(pdim, "pitch_length", None) or 105.0)
    pitch_width = float(getattr(pdim, "pitch_width", None) or 68.0)

    x_dim = getattr(pdim, "x_dim", None)
    y_dim = getattr(pdim, "y_dim", None)
    if x_dim is not None and y_dim is not None:
        x_min = float(getattr(x_dim, "min", -0.5 * pitch_length))
        x_max = float(getattr(x_dim, "max", 0.5 * pitch_length))
        y_min = float(getattr(y_dim, "min", -0.5 * pitch_width))
        y_max = float(getattr(y_dim, "max", 0.5 * pitch_width))
    else:
        x_min, x_max = -0.5 * pitch_length, 0.5 * pitch_length
        y_min, y_max = -0.5 * pitch_width, 0.5 * pitch_width
    return pitch_length, pitch_width, x_min, x_max, y_min, y_max


def _to_centered_meters(
    x: float,
    y: float,
    pitch_length: float,
    pitch_width: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Tuple[float, float]:
    """Convert any linear coordinate box [x_min, x_max] x [y_min, y_max] to centered meters."""
    x_span = x_max - x_min
    y_span = y_max - y_min
    if abs(x_span) < 1e-9 or abs(y_span) < 1e-9:
        return x, y
    xm = ((x - x_min) / x_span - 0.5) * pitch_length
    ym = ((y - y_min) / y_span - 0.5) * pitch_width
    return float(xm), float(ym)


def _kloppy_is_gk(player: Any, gk_ids: Optional[set[str]]) -> bool:
    pid = str(getattr(player, "player_id", player))
    if gk_ids and pid in gk_ids:
        return True
    pos = getattr(player, "position", None)
    if pos is None:
        pos = getattr(player, "starting_position", None)
    if pos is not None:
        text = f"{getattr(pos, 'code', '')} {getattr(pos, 'name', '')} {pos}".upper()
        if "GK" in text or "GOALKEEPER" in text:
            return True
    return False


def _kloppy_player_label(player: Any) -> str:
    name = getattr(player, "full_name", None) or getattr(player, "last_name", None) or getattr(player, "name", None)
    jersey = getattr(player, "jersey_no", None)
    if name:
        return f"{name} (#{jersey})" if jersey is not None else str(name)
    pid = getattr(player, "player_id", player)
    return f"#{jersey}" if jersey is not None else str(pid)


def _kloppy_infer_attack_sign(
    dataset: Any, frame: Any, carrier_player: Any, attacking_direction: Optional[float | str]
) -> float:
    if attacking_direction is not None:
        return _attack_sign(attacking_direction)
    # Try inferring from kloppy Orientation if available (HOME_AWAY / AWAY_HOME)
    meta = getattr(dataset, "metadata", None)
    orient = str(getattr(meta, "orientation", "") or "").upper()
    team = getattr(carrier_player, "team", None)
    ground = str(getattr(team, "ground", "") or "").upper()
    if "HOME_AWAY" in orient or "FIXED_HOME_AWAY" in orient:
        if "HOME" in ground:
            return 1.0
        if "AWAY" in ground:
            return -1.0
    if "AWAY_HOME" in orient:
        if "AWAY" in ground:
            return 1.0
        if "HOME" in ground:
            return -1.0
    return 1.0


def press_cone_from_kloppy(
    dataset: Any,
    frame_idx: Optional[int] = None,
    frame_id: Optional[int] = None,
    carrier_id: Optional[Any] = None,
    attacking_direction: Optional[float | str] = None,
    include_teammates_as_passes: bool = True,
    exclude_goalkeepers: bool = True,
    gk_ids: Optional[Iterable[Any]] = None,
    trailing_window: int = 3,
    config: Optional[PressConeConfig] = None,
) -> PressConeFrameResult:
    """Evaluate PressCone directly on a single frame from a ``kloppy`` ``TrackingDataset``.

    Works with ``kloppy.skillcorner.load(...)``, ``kloppy.skillcorner.load_open_data(...)``,
    ``kloppy.metrica``, ``kloppy.tracab``, or any provider producing a ``TrackingDataset``.

    Velocities are computed strictly causally using only frames ``<= frame_idx``
    (never reading future frames).
    """
    frames = getattr(dataset, "frames", None) or getattr(dataset, "records", None)
    if not frames:
        raise ValueError("kloppy dataset has no frames.")

    if frame_idx is None:
        if frame_id is None:
            raise ValueError("Provide either frame_idx (list index) or frame_id.")
        match_indices = [i for i, fr in enumerate(frames) if getattr(fr, "frame_id", None) == frame_id]
        if not match_indices:
            raise ValueError(f"frame_id={frame_id} not found in kloppy dataset.")
        frame_idx = match_indices[0]

    frame = frames[frame_idx]
    pitch_l, pitch_w, x_min, x_max, y_min, y_max = _kloppy_pitch_transform(dataset)
    meta = getattr(dataset, "metadata", None)
    fps = float(getattr(meta, "frame_rate", None) or 10.0)

    raw_coords = _kloppy_extract_coords_map(frame)
    if not raw_coords:
        raise ValueError(f"No player coordinates found at frame_idx={frame_idx}.")

    coords_m = {
        p: _to_centered_meters(xy[0], xy[1], pitch_l, pitch_w, x_min, x_max, y_min, y_max)
        for p, xy in raw_coords.items()
    }

    # Resolve carrier_player (by carrier_id, or nearest to ball_coordinates)
    carrier_player = None
    if carrier_id is not None:
        target_str = str(carrier_id)
        for p in coords_m:
            if str(getattr(p, "player_id", p)) == target_str or p == carrier_id:
                carrier_player = p
                break
        if carrier_player is None:
            raise ValueError(f"carrier_id={carrier_id!r} not present in frame_idx={frame_idx}.")
    else:
        ball = getattr(frame, "ball_coordinates", None)
        if ball is None or getattr(ball, "x", None) is None or getattr(ball, "y", None) is None:
            raise ValueError("carrier_id not provided and frame.ball_coordinates is missing.")
        bx, by = _to_centered_meters(
            float(ball.x), float(ball.y), pitch_l, pitch_w, x_min, x_max, y_min, y_max
        )
        carrier_player = min(
            coords_m.keys(), key=lambda p: (coords_m[p][0] - bx) ** 2 + (coords_m[p][1] - by) ** 2
        )

    sign = _kloppy_infer_attack_sign(dataset, frame, carrier_player, attacking_direction)

    # Strictly causal trailing velocities using up to trailing_window past frames (same period)
    cur_period = getattr(frame, "period", None)
    past_maps: list[Tuple[int, Dict[Any, Tuple[float, float]]]] = []
    for back in range(1, max(1, int(trailing_window)) + 1):
        prev_i = frame_idx - back
        if prev_i < 0:
            break
        prev_fr = frames[prev_i]
        if cur_period is not None and getattr(prev_fr, "period", None) != cur_period:
            break
        pmap = {
            p: _to_centered_meters(xy[0], xy[1], pitch_l, pitch_w, x_min, x_max, y_min, y_max)
            for p, xy in _kloppy_extract_coords_map(prev_fr).items()
        }
        past_maps.append((back, pmap))

    def _causal_vel(player: Any) -> Tuple[float, float]:
        x_now, y_now = coords_m[player]
        # Prefer the longest available lag up to trailing_window (matches data.py)
        for back, pmap in reversed(past_maps):
            if player in pmap:
                dt = back / fps
                return _clamp_velocity((x_now - pmap[player][0]) / dt, (y_now - pmap[player][1]) / dt)
        return 0.0, 0.0

    carrier_team = getattr(carrier_player, "team", None)
    if carrier_team is None:
        raise ValueError("Carrier player has no `.team` attribute in kloppy frame.")

    gk_set = {str(g) for g in gk_ids} if gk_ids is not None else None
    cx, cy = coords_m[carrier_player]
    cvx, cvy = _causal_vel(carrier_player)

    def_ids: list[Any] = []
    def_labels: list[str] = []
    def_xy_list: list[list[float]] = []
    def_v_list: list[list[float]] = []
    passes_xy_list: list[list[float]] = []
    passes_v_list: list[list[float]] = []
    pass_labels: list[str] = []

    for p, (px, py) in coords_m.items():
        if p == carrier_player:
            continue
        p_team = getattr(p, "team", None)
        vx, vy = _causal_vel(p)
        if p_team != carrier_team:
            if exclude_goalkeepers and _kloppy_is_gk(p, gk_set):
                continue
            def_ids.append(getattr(p, "player_id", p))
            def_labels.append(_kloppy_player_label(p))
            def_xy_list.append([px * sign, py * sign])
            def_v_list.append([vx * sign, vy * sign])
        elif include_teammates_as_passes:
            if exclude_goalkeepers and _kloppy_is_gk(p, gk_set):
                continue
            passes_xy_list.append([px * sign, py * sign])
            passes_v_list.append([vx * sign, vy * sign])
            pass_labels.append(_kloppy_player_label(p))

    fi = FrameInput(
        carrier_id=getattr(carrier_player, "player_id", carrier_player),
        carrier_name=_kloppy_player_label(carrier_player),
        carrier_xy=np.array([cx * sign, cy * sign], dtype=np.float64),
        carrier_v=np.array([cvx * sign, cvy * sign], dtype=np.float64),
        def_ids=def_ids,
        def_labels=def_labels,
        def_xy=np.array(def_xy_list, dtype=np.float64).reshape(-1, 2),
        def_v=np.array(def_v_list, dtype=np.float64).reshape(-1, 2),
        def_det=np.ones(len(def_ids), dtype=bool),
        passes_xy=(
            np.array(passes_xy_list, dtype=np.float64).reshape(-1, 2) if passes_xy_list else None
        ),
        passes_v=(
            np.array(passes_v_list, dtype=np.float64).reshape(-1, 2) if passes_v_list else None
        ),
        pass_labels=pass_labels,
        pitch_length=pitch_l,
        pitch_width=pitch_w,
        frame_id=getattr(frame, "frame_id", frame_idx),
        source="kloppy",
    )
    return evaluate_frame_input(fi, config=config)


# ---------------------------------------------------------------------------
# 2. SkillCorner MatchData & Generic Tidy DataFrame adapters
# ---------------------------------------------------------------------------


def press_cone_from_skillcorner(
    match: Any,
    frame: int,
    carrier_id: Optional[int] = None,
    attacking_side: str = "left_to_right",
    player_names: Optional[Mapping[int, str]] = None,
    passes_xy: Optional[np.ndarray] = None,
    passes_v: Optional[np.ndarray] = None,
    passes_xt: Optional[np.ndarray] = None,
    pass_labels: Optional[Sequence[str]] = None,
    include_teammates_as_passes: bool = True,
    exclude_goalkeepers: bool = True,
    config: Optional[PressConeConfig] = None,
) -> PressConeFrameResult:
    """Evaluate PressCone on any frame from ``presscone.data.load_match(...)``."""
    snap = match.frame_index.get(int(frame))
    if snap is None:
        raise ValueError(f"Frame {frame} not found in MatchData {match.match_id}.")

    pids = snap["player_id"]
    tids = snap["team_id"]
    xs = snap["x"]
    ys = snap["y"]
    vxs = snap["vx"]
    vys = snap["vy"]
    dets = snap["is_detected"]

    if carrier_id is None:
        # Infer carrier from nearest player to ball
        ball_xy = None
        for per in (1, 2, 3, 4):
            ball_xy = match.frame_ball_xy.get((per, int(frame)))
            if ball_xy is not None:
                break
        if ball_xy is None:
            raise ValueError(f"carrier_id not provided and no ball position at frame {frame}.")
        dists = (xs - ball_xy[0]) ** 2 + (ys - ball_xy[1]) ** 2
        ci = int(np.argmin(dists))
        carrier_id = int(pids[ci])
    else:
        c_idx = np.where(pids == int(carrier_id))[0]
        if len(c_idx) == 0:
            raise ValueError(f"carrier_id={carrier_id} not present at frame {frame}.")
        ci = int(c_idx[0])

    sign = _attack_sign(attacking_side)
    att_team = int(tids[ci])
    names = player_names or {}
    gk_ids = getattr(match, "gk_ids", set())

    def _lbl(pid: int) -> str:
        return names.get(pid, f"ID {pid}")

    def_ids: list[int] = []
    def_labels: list[str] = []
    def_xy_list: list[list[float]] = []
    def_v_list: list[list[float]] = []
    def_det_list: list[bool] = []
    auto_p_xy: list[list[float]] = []
    auto_p_v: list[list[float]] = []
    auto_p_lbl: list[str] = []

    for i in range(len(pids)):
        if i == ci:
            continue
        pid = int(pids[i])
        if exclude_goalkeepers and pid in gk_ids:
            continue
        if int(tids[i]) != att_team:
            def_ids.append(pid)
            def_labels.append(_lbl(pid))
            def_xy_list.append([float(xs[i]) * sign, float(ys[i]) * sign])
            def_v_list.append([float(vxs[i]) * sign, float(vys[i]) * sign])
            def_det_list.append(bool(dets[i]))
        elif include_teammates_as_passes and passes_xy is None:
            auto_p_xy.append([float(xs[i]) * sign, float(ys[i]) * sign])
            auto_p_v.append([float(vxs[i]) * sign, float(vys[i]) * sign])
            auto_p_lbl.append(_lbl(pid))

    if passes_xy is not None:
        p_xy_arr = np.asarray(passes_xy, dtype=np.float64).reshape(-1, 2)
        p_v_arr = np.asarray(passes_v, dtype=np.float64).reshape(-1, 2) if passes_v is not None else None
        p_lbls = list(pass_labels) if pass_labels is not None else []
    elif auto_p_xy:
        p_xy_arr = np.array(auto_p_xy, dtype=np.float64)
        p_v_arr = np.array(auto_p_v, dtype=np.float64)
        p_lbls = auto_p_lbl
    else:
        p_xy_arr = None
        p_v_arr = None
        p_lbls = []

    fi = FrameInput(
        carrier_id=int(carrier_id),
        carrier_name=_lbl(int(carrier_id)),
        carrier_xy=np.array([float(xs[ci]) * sign, float(ys[ci]) * sign], dtype=np.float64),
        carrier_v=np.array([float(vxs[ci]) * sign, float(vys[ci]) * sign], dtype=np.float64),
        def_ids=def_ids,
        def_labels=def_labels,
        def_xy=np.array(def_xy_list, dtype=np.float64).reshape(-1, 2),
        def_v=np.array(def_v_list, dtype=np.float64).reshape(-1, 2),
        def_det=np.array(def_det_list, dtype=bool),
        passes_xy=p_xy_arr,
        passes_v=p_v_arr,
        passes_xt=np.asarray(passes_xt, dtype=np.float64) if passes_xt is not None else None,
        pass_labels=p_lbls,
        pitch_length=float(match.pitch_length),
        pitch_width=float(match.pitch_width),
        frame_id=int(frame),
        source=f"SkillCorner ({match.match_id})",
    )
    return evaluate_frame_input(fi, config=config)


def press_cone_from_frame_df(
    df: pd.DataFrame,
    carrier_id: Any,
    frame: Optional[int] = None,
    attacking_direction: float | str = "left_to_right",
    frame_col: str = "frame",
    player_col: str = "player_id",
    team_col: str = "team_id",
    x_col: str = "x",
    y_col: str = "y",
    vx_col: str = "vx",
    vy_col: str = "vy",
    name_col: Optional[str] = None,
    detected_col: Optional[str] = None,
    is_gk_col: Optional[str] = None,
    include_teammates_as_passes: bool = True,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    config: Optional[PressConeConfig] = None,
) -> PressConeFrameResult:
    """Evaluate PressCone on a tidy long-format DataFrame (one row per player)."""
    sub = df[df[frame_col] == frame] if (frame is not None and frame_col in df.columns) else df
    if sub.empty:
        raise ValueError("Filtered frame DataFrame is empty.")

    c_rows = sub[sub[player_col] == carrier_id]
    if c_rows.empty:
        raise ValueError(f"carrier_id={carrier_id!r} not found in DataFrame.")
    crow = c_rows.iloc[0]
    sign = _attack_sign(attacking_direction)
    att_team = crow[team_col]

    def _get_name(row: pd.Series) -> str:
        if name_col and name_col in row.index and pd.notna(row[name_col]):
            return str(row[name_col])
        return str(row[player_col])

    def_ids: list[Any] = []
    def_labels: list[str] = []
    def_xy_list: list[list[float]] = []
    def_v_list: list[list[float]] = []
    def_det_list: list[bool] = []
    p_xy_list: list[list[float]] = []
    p_v_list: list[list[float]] = []
    p_labels: list[str] = []

    for _, row in sub.iterrows():
        if row[player_col] == carrier_id:
            continue
        if is_gk_col and is_gk_col in row.index and bool(row[is_gk_col]):
            continue
        vx = float(row[vx_col]) if vx_col in row.index and pd.notna(row[vx_col]) else 0.0
        vy = float(row[vy_col]) if vy_col in row.index and pd.notna(row[vy_col]) else 0.0
        if row[team_col] != att_team:
            def_ids.append(row[player_col])
            def_labels.append(_get_name(row))
            def_xy_list.append([float(row[x_col]) * sign, float(row[y_col]) * sign])
            def_v_list.append([vx * sign, vy * sign])
            det = bool(row[detected_col]) if (detected_col and detected_col in row.index) else True
            def_det_list.append(det)
        elif include_teammates_as_passes:
            p_xy_list.append([float(row[x_col]) * sign, float(row[y_col]) * sign])
            p_v_list.append([vx * sign, vy * sign])
            p_labels.append(_get_name(row))

    cvx = float(crow[vx_col]) if vx_col in crow.index and pd.notna(crow[vx_col]) else 0.0
    cvy = float(crow[vy_col]) if vy_col in crow.index and pd.notna(crow[vy_col]) else 0.0
    fi = FrameInput(
        carrier_id=carrier_id,
        carrier_name=_get_name(crow),
        carrier_xy=np.array([float(crow[x_col]) * sign, float(crow[y_col]) * sign], dtype=np.float64),
        carrier_v=np.array([cvx * sign, cvy * sign], dtype=np.float64),
        def_ids=def_ids,
        def_labels=def_labels,
        def_xy=np.array(def_xy_list, dtype=np.float64).reshape(-1, 2),
        def_v=np.array(def_v_list, dtype=np.float64).reshape(-1, 2),
        def_det=np.array(def_det_list, dtype=bool),
        passes_xy=np.array(p_xy_list, dtype=np.float64).reshape(-1, 2) if p_xy_list else None,
        passes_v=np.array(p_v_list, dtype=np.float64).reshape(-1, 2) if p_v_list else None,
        pass_labels=p_labels,
        pitch_length=pitch_length,
        pitch_width=pitch_width,
        frame_id=frame,
        source="DataFrame",
    )
    return evaluate_frame_input(fi, config=config)
