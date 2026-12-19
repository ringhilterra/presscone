"""Tests for PressCone kloppy/DataFrame adapters and downstream metrics."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from presscone import (
    PressConeConfig,
    attribute_press_credit,
    optimize_press_velocity,
    press_cone,
    press_cone_event_features,
    press_cone_from_frame_df,
    press_cone_from_kloppy,
)


# ---------------------------------------------------------------------------
# Lightweight duck-typed kloppy mocks (zero external dependency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MockTeam:
    team_id: str
    name: str
    ground: str


@dataclass(frozen=True)
class _MockPlayer:
    player_id: str
    full_name: str
    jersey_no: int
    team: _MockTeam
    position: str = "MF"


@dataclass(frozen=True)
class _MockPoint:
    x: float
    y: float


@dataclass(frozen=True)
class _MockPlayerData:
    coordinates: _MockPoint


def _build_mock_kloppy_dataset(normalized: bool = False):
    home = _MockTeam("H", "Melbourne City", "HOME")
    away = _MockTeam("A", "Macarthur FC", "AWAY")

    carrier = _MockPlayer("23", "M. Tilio", 23, home, "RW")
    mate = _MockPlayer("7", "M. Leckie", 7, home, "RM")
    def1 = _MockPlayer("13", "I. Vujica", 13, away, "LWB")
    def2 = _MockPlayer("44", "M. Jakolis", 44, away, "CF")
    gk = _MockPlayer("12", "F. Kurto", 12, away, "GK")

    pitch_l, pitch_w = 105.0, 68.0

    def _pt(xm: float, ym: float) -> _MockPoint:
        if normalized:
            return _MockPoint((xm / pitch_l) + 0.5, (ym / pitch_w) + 0.5)
        return _MockPoint(xm, ym)

    # 5 frames at 10 Hz (0.1s per frame): frame_idx=3 is evaluation frame; frame_idx=4 is future
    frames = []
    for i in range(5):
        dt = (i - 3) * 0.1
        pdata = {
            carrier: _MockPlayerData(_pt(15.0 + 0.8 * dt, -32.2 - 0.4 * dt)),
            mate: _MockPlayerData(_pt(23.0, -18.0)),
            def1: _MockPlayerData(_pt(18.2 - 2.8 * dt, -30.2 - 1.6 * dt)),
            def2: _MockPlayerData(_pt(11.5 + 1.4 * dt, -28.8 - 2.2 * dt)),
            gk: _MockPlayerData(_pt(49.0, 0.0)),
        }
        frames.append(
            SimpleNamespace(
                frame_id=100 + i,
                period=1,
                ball_coordinates=_pt(15.0 + 0.8 * dt, -32.2 - 0.4 * dt),
                players_data=pdata,
            )
        )

    if normalized:
        x_dim = SimpleNamespace(min=0.0, max=1.0)
        y_dim = SimpleNamespace(min=0.0, max=1.0)
    else:
        x_dim = SimpleNamespace(min=-pitch_l / 2, max=pitch_l / 2)
        y_dim = SimpleNamespace(min=-pitch_w / 2, max=pitch_w / 2)

    meta = SimpleNamespace(
        frame_rate=10.0,
        orientation="HOME_AWAY",
        pitch_dimensions=SimpleNamespace(
            pitch_length=pitch_l, pitch_width=pitch_w, x_dim=x_dim, y_dim=y_dim
        ),
    )
    return SimpleNamespace(frames=frames, metadata=meta)


def test_kloppy_adapter_metric_and_normalized_match(tmp_path):
    ds_m = _build_mock_kloppy_dataset(normalized=False)
    ds_n = _build_mock_kloppy_dataset(normalized=True)

    out_m = press_cone_from_kloppy(ds_m, frame_id=103)  # auto-infers carrier from ball
    out_n = press_cone_from_kloppy(ds_n, frame_idx=3, carrier_id="23")

    assert out_m.frame.carrier_id == "23"
    assert "F. Kurto (#12)" not in out_m.frame.def_labels  # GK excluded
    assert np.isclose(out_m.result.carry_closure_total, out_n.result.carry_closure_total, atol=1e-10)
    assert np.allclose(out_m.result.shapley_defenders, out_n.result.shapley_defenders, atol=1e-10)
    assert out_m.result.shapley_boundary > 0.15

    # Strictly causal: perturbing future frame_idx=4 must not alter result at frame_idx=3
    ds_future = _build_mock_kloppy_dataset(normalized=False)
    for p in list(ds_future.frames[4].players_data.keys()):
        ds_future.frames[4].players_data[p] = _MockPlayerData(_MockPoint(0.0, 0.0))
    out_future = press_cone_from_kloppy(ds_future, frame_idx=3, carrier_id="23")
    assert np.isclose(out_m.result.carry_closure_total, out_future.result.carry_closure_total, atol=1e-12)

    # Helpers: summary, credit_table, plot, plot_raw_frame
    tbl = out_m.credit_table()
    assert np.isclose(tbl["shapley_carry"].sum(), out_m.result.carry_closure_total, atol=1e-12)
    p1 = tmp_path / "kloppy_raw.png"
    p2 = tmp_path / "kloppy_presscone.png"
    out_m.plot_raw_frame(save_path=str(p1))
    out_m.plot(save_path=str(p2))
    assert p1.exists() and p1.stat().st_size > 10_000
    assert p2.exists() and p2.stat().st_size > 10_000


def test_tidy_frame_df_adapter():
    df = pd.DataFrame(
        [
            {"frame": 10, "player_id": 1, "team_id": 100, "name": "Carrier", "x": 5.0, "y": 0.0, "vx": 1.0, "vy": 0.0, "is_gk": False},
            {"frame": 10, "player_id": 2, "team_id": 100, "name": "Mate", "x": 18.0, "y": 3.0, "vx": 0.0, "vy": 0.0, "is_gk": False},
            {"frame": 10, "player_id": 3, "team_id": 200, "name": "DefA", "x": 8.5, "y": 1.0, "vx": -2.5, "vy": -0.5, "is_gk": False},
            {"frame": 10, "player_id": 4, "team_id": 200, "name": "DefB", "x": 4.0, "y": -3.5, "vx": 0.5, "vy": 2.0, "is_gk": False},
        ]
    )
    out = press_cone_from_frame_df(df, carrier_id=1, frame=10, name_col="name", is_gk_col="is_gk")
    assert out.frame.carrier_name == "Carrier"
    assert out.result.n_pass_options == 1
    assert out.result.carry_closure_total > 0.2


def test_event_features_and_outcome_attribution():
    cfg = PressConeConfig()
    res = press_cone(
        carrier_xy=np.array([15.0, -32.2]),
        carrier_v=np.array([0.8, -0.4]),
        def_xy=np.array([[18.2, -30.2], [11.5, -28.8], [21.0, -21.0]]),
        def_v=np.array([[-2.8, -1.6], [1.4, -2.2], [-0.5, -1.2]]),
        passes_xy=np.array([[22.0, -16.0], [6.5, -30.5]]),
        config=cfg,
    )
    feats = press_cone_event_features(res, def_ids=["D1", "D2", "D3"])
    assert feats["top_presser_id"] == "D1"
    assert feats["second_presser_id"] == "D2"
    assert feats["phi_support"] > 0.1
    assert 0.0 <= feats["complementarity_ratio"] <= 1.0
    assert np.isclose(
        feats["phi_1st"] + feats["phi_support"] + feats["phi_boundary"],
        feats["carry_closure_total"],
        atol=1e-12,
    )

    credit = attribute_press_credit(res, def_ids=["D1", "D2", "D3"], outcome_value=1.0, pass_weight=0.2)
    assert np.isclose(sum(credit.values()), 1.0, atol=1e-12)
    assert credit["D2"] > 0.0  # supporting defender receives non-zero indirect credit


def test_optimize_press_velocity_respects_physics_and_improves():
    cfg = PressConeConfig()
    # Defender starts moving away from the carrier -> adjusting velocity toward carrier must improve closure
    c_xy = np.array([0.0, 0.0])
    c_v = np.array([1.0, 0.0])
    d_xy = np.array([[5.5, 1.5], [-4.0, -5.0]])
    d_v = np.array([[2.0, 1.5], [0.5, 0.5]])
    passes_xy = np.array([[14.0, 2.0], [10.0, -8.0]])

    opt = optimize_press_velocity(
        c_xy, c_v, d_xy, d_v, def_idx=0, passes_xy=passes_xy, config=cfg, dt_adjust_s=0.6
    )
    dv = float(np.hypot(*(opt.optimal_v - opt.baseline_v)))
    spd = float(np.hypot(*opt.optimal_v))
    assert dv <= cfg.def_accel_mps2 * 0.6 + 1e-6
    assert spd <= cfg.def_vmax_mps + 1e-6
    assert opt.delta_objective > 0.05
    assert opt.optimal_result.carry_closure_total > opt.baseline_result.carry_closure_total
