"""Unit tests for PressCone mathematical invariants and physics sanity checks."""

import numpy as np
import pytest

from presscone import PressConeConfig, press_cone


def test_shapley_efficiency_and_decomposition():
    """Sum of Shapley values must equal total closure exactly; unique + shared == shapley."""
    cfg = PressConeConfig(horizon_s=1.2, def_accel_mps2=4.0, include_boundary=True)
    res = press_cone(
        carrier_xy=np.array([10.0, 31.0]),  # near touchline
        carrier_v=np.array([2.0, 0.5]),
        def_xy=np.array([[13.0, 30.0], [12.0, 26.5], [16.0, 29.0]]),
        def_v=np.array([[-3.0, 0.5], [-1.0, 2.0], [-2.0, 0.0]]),
        passes_xy=np.array([[22.0, 25.0], [18.0, 15.0], [5.0, 20.0]]),
        passes_xt=np.array([0.05, 0.03, 0.01]),
        config=cfg,
    )
    assert np.isclose(
        res.shapley_defenders.sum() + res.shapley_boundary,
        res.carry_closure_total,
        atol=1e-12,
    )
    assert np.allclose(
        res.unique_defenders + res.shared_defenders, res.shapley_defenders, atol=1e-12
    )
    assert np.isclose(
        res.unique_boundary + res.shared_boundary, res.shapley_boundary, atol=1e-12
    )
    assert np.isclose(
        res.shapley_inbounds_defenders.sum(), res.carry_closure_inbounds, atol=1e-12
    )
    assert np.isclose(
        res.pass_shapley_defenders.sum(), res.pass_closure_unweighted, atol=1e-12
    )
    assert res.shapley_boundary > 0.1  # touchline contributes meaningfully near y=31


def test_symmetry_equal_credit():
    """Two symmetrically placed defenders must receive identical Shapley credit."""
    cfg = PressConeConfig(
        horizon_s=1.2, carrier_accel_mps2=None, include_boundary=False
    )
    res = press_cone(
        carrier_xy=np.array([0.0, 0.0]),
        carrier_v=np.array([0.0, 0.0]),
        def_xy=np.array([[4.0, 2.0], [4.0, -2.0]]),
        def_v=np.array([[-2.0, -1.0], [-2.0, 1.0]]),
        config=cfg,
    )
    assert np.isclose(res.shapley_defenders[0], res.shapley_defenders[1], atol=1e-12)
    assert res.shapley_defenders[0] > 0.0


def test_exact_leave_one_out_matches_unique():
    """Unique lock must equal the exact closure drop when removing that single defender."""
    cfg = PressConeConfig(horizon_s=1.2, def_accel_mps2=3.5, include_boundary=True)
    c_xy = np.array([0.0, 30.0])
    c_v = np.array([1.0, 0.0])
    d_xy = np.array([[3.5, 29.0], [4.0, 25.0], [-2.0, 28.0]])
    d_v = np.array([[-2.0, 0.0], [0.0, 2.0], [2.5, 0.5]])
    full = press_cone(c_xy, c_v, d_xy, d_v, config=cfg)

    for i in range(len(d_xy)):
        keep = [j for j in range(len(d_xy)) if j != i]
        sub = press_cone(c_xy, c_v, d_xy[keep], d_v[keep], config=cfg)
        loo_drop = full.carry_closure_total - sub.carry_closure_total
        assert np.isclose(full.unique_defenders[i], loo_drop, atol=1e-12)


def test_closing_defender_covers_more_than_retreating():
    """A defender sprinting toward the carrier must close more escape space than one sprinting away."""
    cfg = PressConeConfig(
        horizon_s=1.2, def_accel_mps2=4.0, carrier_accel_mps2=None, include_boundary=False
    )
    c_xy = np.array([0.0, 0.0])
    c_v = np.array([0.0, 0.0])
    d_xy = np.array([[5.0, 0.0]])

    closing = press_cone(c_xy, c_v, d_xy, np.array([[-5.0, 0.0]]), config=cfg)
    static = press_cone(c_xy, c_v, d_xy, np.array([[0.0, 0.0]]), config=cfg)
    retreating = press_cone(c_xy, c_v, d_xy, np.array([[5.0, 0.0]]), config=cfg)

    assert closing.carry_closure_total > static.carry_closure_total > retreating.carry_closure_total


def test_in_contact_full_closure():
    """A defender already within R0 of the carrier achieves 100% carry closure."""
    cfg = PressConeConfig(capture_radius_m=1.2, include_boundary=False)
    res = press_cone(
        carrier_xy=np.array([0.0, 0.0]),
        carrier_v=np.array([1.0, 0.0]),
        def_xy=np.array([[0.5, 0.0]]),
        def_v=np.array([[0.0, 0.0]]),
        config=cfg,
    )
    assert np.isclose(res.carry_closure_total, 1.0, atol=1e-12)


def test_pass_ray_blocked_by_intercepting_defender():
    """A defender standing directly on the pass lane blocks the pass; one far away does not."""
    cfg = PressConeConfig(horizon_s=1.2, def_accel_mps2=4.0, pass_speed_mps=15.0)
    res_block = press_cone(
        carrier_xy=np.array([0.0, 0.0]),
        carrier_v=np.array([0.0, 0.0]),
        def_xy=np.array([[7.0, 0.0]]),
        def_v=np.array([[0.0, 0.0]]),
        passes_xy=np.array([[15.0, 0.0]]),
        config=cfg,
    )
    res_open = press_cone(
        carrier_xy=np.array([0.0, 0.0]),
        carrier_v=np.array([0.0, 0.0]),
        def_xy=np.array([[7.0, 15.0]]),
        def_v=np.array([[0.0, 0.0]]),
        passes_xy=np.array([[15.0, 0.0]]),
        config=cfg,
    )
    assert res_block.pass_closure_unweighted == 1.0
    assert res_open.pass_closure_unweighted == 0.0


def test_empty_defenders_and_center_pitch_no_boundary():
    """With no defenders in the center of the pitch, closure is zero."""
    cfg = PressConeConfig(horizon_s=1.2, include_boundary=True)
    res = press_cone(
        carrier_xy=np.array([0.0, 0.0]),
        carrier_v=np.array([0.0, 0.0]),
        def_xy=np.zeros((0, 2)),
        def_v=np.zeros((0, 2)),
        config=cfg,
    )
    assert res.carry_closure_total == 0.0
    assert res.shapley_boundary == 0.0
    assert res.carry_closure_inbounds == 0.0


def test_causal_velocity_never_reads_future():
    """Modifying a player's future frame position must never change velocity at frame t."""
    import pandas as pd
    from presscone.data import compute_causal_velocities

    df1 = pd.DataFrame(
        {
            "period": [1, 1, 1, 1, 1],
            "player_id": [7, 7, 7, 7, 7],
            "frame": [10, 11, 12, 13, 14],
            "x": [0.0, 0.5, 1.0, 1.5, 2.0],
            "y": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    df2 = df1.copy()
    df2.loc[4, "x"] = 99.0  # drastic change at future frame 14

    v1 = compute_causal_velocities(df1)
    v2 = compute_causal_velocities(df2)
    # Frame 13 velocity must be 100% identical despite future perturbation at frame 14
    assert np.isclose(v1.loc[3, "vx_causal"], v2.loc[3, "vx_causal"], atol=1e-12)
    assert np.isclose(v1.loc[3, "vx_causal"], 5.0, atol=1e-5)


def test_hero_figure_renders(tmp_path):
    """Core hero visualization renders a valid PNG cleanly with synthetic tracking inputs."""
    from presscone.viz import plot_presscone_hero

    cfg = PressConeConfig()
    carrier_xy = np.array([15.0, -32.2])
    carrier_v = np.array([0.8, -0.4])
    def_xy = np.array([[18.2, -30.2], [11.5, -28.8], [21.0, -21.0]])
    def_v = np.array([[-2.8, -1.6], [1.4, -2.2], [-0.5, -1.2]])
    def_det = np.array([True, True, True])
    passes_xy = np.array([[22.0, -16.0], [6.5, -30.5]])

    res = press_cone(carrier_xy, carrier_v, def_xy, def_v, passes_xy=passes_xy, config=cfg)
    out_png = tmp_path / "hero.png"
    plot_presscone_hero(
        carrier_xy, carrier_v, def_xy, def_v, def_det,
        ["Presser 1", "Support 2", "Support 3"], res, cfg,
        passes_xy=passes_xy, pass_labels=["Forward (blocked)", "Outlet (open)"],
        carrier_name="Carrier",
        save_path=str(out_png),
    )
    assert out_png.exists() and out_png.stat().st_size > 10_000

