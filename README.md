# PressCone: Velocity-Space Escape Closure & Exact Collective Pressing Credit

**PressCone measures which carries a press closes and shares the credit between defenders and the touchline.**

## 1. The Coaching Question

At 6:13 in Melbourne City vs. Macarthur FC, winger Marco Tilio receives near the right touchline. Ivan Vujica is 3.7 metres away, yet every forward carry in the model is closed. He passes back to Nathaniel Atkinson.

Distance alone misses second defender Marin Jakoliš cutting off the inside-back escape lane, and the touchline acting as an **11th defender** pinning Tilio wide.

![PressCone hero: Melbourne City vs Macarthur FC freeze-frame, carrier velocity-space escape dial, and exact Shapley attribution](figures/fig1_mechanism.png)

## 2. How PressCone Works

PressCone adapts **Velocity Obstacles** from robotics to football tracking data, unifying carries, passing lanes, and pitch boundaries in one 2D velocity space:

1. **Carrier feasible escape dial.** From the carrier's strictly past-only velocity, we build a symmetric equal-area grid of escape velocities `u` reachable within max speed (`6.5 m/s`) and steering acceleration (`4.5 m/s²` over `0.8 s`).
2. **Acceleration-buffered Velocity Obstacles.** Over horizon `T = 1.2 s`, each defender with trailing velocity `v_i` closes any carrier velocity `u` entering their reachable capture radius `R(t) = 1.2 m + 0.5 · a_max · max(0, t - 0.2 s)²` (capped by `v_max = 8.5 m/s`). Moving defenders project dynamic cones forward while bounded acceleration prevents unrealistic teleportation.
3. **Touchline as the 11th defender.** Any escape velocity exiting the pitch within `T` is closed by the boundary half-plane. We track both total closure and in-bounds-only defender closure so sideline proximity never masquerades as defensive effort.
4. **Pass-ray unification.** A candidate pass to teammate `k` at `15 m/s` maps to a single velocity ray over flight time `T_k`, evaluated with the same defender cones.
5. **Exact linear-time Shapley credit (`1 / m(u)`).** Whenever `m(u)` agents (defenders plus touchline) cover velocity `u`, cooperative game theory proves each agent's exact Shapley share there is `1 / m(u)`. Summing over the grid gives exact additivity (`sum(phi_i) == total_closure`) in microseconds—no `2^N` enumeration or Monte Carlo noise—and splits every defender's credit into **unique lock** (`m(u) = 1`, exact leave-one-out drop) and **shared cover** (`m(u) >= 2`).

In **Figure 1**, Vujica supplies 46.5% of the trap (31.8% unique), Jakoliš adds 24.1% (18.8% unique), and the touchline supplies 23.0%, leaving only a 6.4% backward sliver open while closing 100% of forward carry velocities and blocking the forward pass to Mathew Leckie.

Earlier in the same match (1:22), K. Rahmani receives with a defender 3.62 m away, almost identical to Tilio’s 3.67 m. All 114 sampled forward carries are open for Rahmani. He advances and completes a forward pass.

## 3. Held-Out Validation Across 20 A-League Matches

Using only the official SkillCorner A-League 2024/25 open dataset (`14,944` pre-contact open-play possessions with `d_min > 1.5 m`), we locked physics parameters on 5 development matches and evaluated strictly out-of-sample on **15 untouched holdout matches** (`n = 10,977` possessions; `n = 8,083` completed passes). All velocities are strictly causal (past frames only), and all outcomes use fixed forward windows avoiding `phase_of_play`, `lead_to_shot`, and raw turnover-confounded EPV.

![Locked 15-match held-out validation: dose-response curves, baseline AUROC benchmark, Broadcast FOV audit, and zone-level Shapley decomposition](figures/fig2_results.png)

- **Monotonic zero-ML signal (Figure 2A):** Moving from the lowest (`0–20%`) to highest (`80–100%`) PressCone closure quintile raises forced backward passes from **9% to 29%**, forced backward-or-turnover outcomes from **21% to 54%**, and failed 4-second progressive escapes from **51% to 77%**.
- **Beats static, distance, and pressure baselines (Figure 2B):** On held-out forced backward passes, zero-ML `PressCone` reaches **0.662 AUROC** (`95%` match-clustered CI `[0.641, 0.682]`), beating static `1.3 m` disks (`0.614`, `+0.050`, CI `[+0.036, +0.063]`), SkillCorner's pressure flag (`0.619`, `+0.048`), and nearest-defender distance (`0.642`). Context-adjusted dynamic PressCone beats static disks in **13/15 to 14/15** held-out matches across all four targets, adds **`+0.019`** (`14/15` matches) over SkillCorner pressure plus passing options on forced backward passes, and adds **`+0.013`** (`14/15`) on killing 4-second progressive escapes. Circular-shift defender placebos collapse to `0.473–0.487`.
- **Collective press matters for regains:** Inside active presses (`d_min <= 8 m`), adding supporting defenders and touchline Shapley on top of the first presser lifts 4-second regain AUROC by **`+0.026`** (`0.596 → 0.622`, **14/15** held-out matches) and failed progressive escapes in **15/15** matches.
- **Broadcast-FOV resilient (6× cleaner than full-block models):** Because PressCone is ball-proximal, **96.3%** of held-out possessions have the carrier and *every* active Shapley defender camera-detected (`is_detected == True`), versus only **16.2%** where all 10 outfield defenders are visible. Every held-out lift holds unchanged on the 100% camera-detected subset.
- **Tactical structure everywhere on the pitch (Figure 2C):** PressCone applies to *any* open-play tracking frame, not just sideline traps. In central (`99.3%` defender-driven, `0.7%` touchline) and half-space (`99.2%` defender-driven, `0.8%` touchline) zones, closure captures closing momentum, pincers, and pass cover shadows; in wide zones (`|y| >= 24 m`), the touchline automatically accounts for **25.2%** of trap closure without inflating defender credit. Across multi-defender presses (`>= 2` active defenders), supporting defenders supply **29.3%** of closure with **23.7%** shared overlap.

## 4. Built for SkillCorner, Clubs & the Open-Source Ecosystem

PressCone is designed as a lightweight, zero-ML primitive (`microseconds/frame`, pure NumPy) that drops straight into existing tracking workflows and powers higher-level metrics:

- **SkillCorner `dynamic_events` enrichment:** Because PressCone is ball-proximal (`96.3%` broadcast-visible vs. `16.2%` for full-block models) and requires no league-specific ML retraining, `press_cone_event_features()` can enrich `player_possession` and `passing_option` feeds—upgrading categorical pressure flags into continuous carry closure, forward suppression, touchline-adjusted defender effort, and multi-defender Shapley splits (`+0.019` AUROC in `14/15` matches over SkillCorner pressure + passing options).
- **Indirect credit & collective pressing metrics for clubs:** `attribute_press_credit()` distributes forced-backward passes, regains, or xT prevented across *all* contributing defenders—crediting off-ball support pressers (unique lane locks) and cover-shadow pass blockers alongside the 1st presser—while `complementarity_ratio` (`unique / total`) separates coordinated traps from redundant swarming.
- **Counterfactual press optimization:** `optimize_press_velocity()` searches physically reachable velocity adjustments (`||Δv|| <= a_max · Δt`, `||v|| <= v_max`) in milliseconds to surface "closure left on the table" and optimal closing angles on broken presses.
- **Walkthrough notebook:** See [`examples/presscone_quickstart.ipynb`](examples/presscone_quickstart.ipynb) for an end-to-end example on real SkillCorner data (Match `2006229`), covering raw frame visualization, wide and central (`0%` touchline) PressCone diagnostics, the `kloppy` adapter, indirect credit attribution, and press optimization.

## 5. Limitations & Honest Scope

PressCone models a 1.2-second kinematic freeze-frame with fixed ball speed (`15 m/s`) and binary capture boundaries; it ignores lofted passes, body-pose turn asymmetry, and defender deception. The tracking possession tag can disagree with completed-pass events, including at 6:13. Interpret tracking-based regain labels with caution. While per-match top-presser Shapley shows moderate stability (`ICC(1,1) = 0.495` across 56 players with `>= 3` matches), 20 matches remain too small for definitive individual player leaderboards—we position PressCone as a unit-level coaching diagnostic, clip-triage primitive, and building block for full-season club/provider metrics.

## 6. Quickstart & Drop-In `kloppy` / SkillCorner Adapters

Pure NumPy, MIT-licensed, with zero extra mandatory dependencies for `kloppy` or ML libraries:

```python
# 1) Direct NumPy API (any tracking feed)
import numpy as np
from presscone import PressConeConfig, press_cone

res = press_cone(
    carrier_xy=np.array([15.0, -32.2]), carrier_v=np.array([0.8, -0.4]),
    def_xy=np.array([[18.2, -30.2], [11.5, -28.8]]),
    def_v=np.array([[-2.8, -1.6], [1.4, -2.2]]),
    passes_xy=np.array([[22.0, -16.0], [6.5, -30.5]]),
    config=PressConeConfig(),
)
print(res.carry_closure_total, res.shapley_defenders, res.shapley_boundary)
```

```python
# 2) Drop-in kloppy adapter (auto-handles pitch dims, orientation, GK filtering & causal velocity)
from presscone import press_cone_from_kloppy

# Works with SkillCorner, Metrica, Tracab, Second Spectrum, etc.
out = press_cone_from_kloppy(kloppy_dataset, frame_id=3749, carrier_id="159941")
out.print_summary()            # Exact Shapley table (1st presser, Support, Pass Cover, Touchline)
out.plot(save_path="cone.png") # 3-panel Pitch Snapshot | Escape Dial | Shapley visual
```

Reproduce offline tests and the full 20-match SkillCorner pipeline (official data downloads automatically on first run):

```bash
pip install -e ".[dev,reproduce]"
pytest -q
python scripts/run_holdout.py && python scripts/make_figures.py
```
