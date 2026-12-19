# PressCone: Mathematical Formulation & Parameters

This document supplements [README.md](../README.md) with the exact equations and configurable defaults in `PressConeConfig`. For full 20-match validation tables, see [EVALUATION.md](EVALUATION.md).

---

## 1. Coordinate Frame & Causal Velocities

Every tracking frame is oriented so the ball carrier's team attacks toward $`+x`$ on the centered pitch $`[-L/2, L/2] \times [-W/2, W/2]`$ (default $`L = 105\,\text{m}`$, $`W = 68\,\text{m}`$).

To avoid reading future frames, velocities are computed strictly from past positions ($`t' \le t`$) using a 3-frame trailing difference at frame rate $`f`$ (falling back to 2 frames or 1 frame near tracking gaps, clamped to $`\pm 12\,\text{m/s}`$):

```math
\mathbf{v}_j(t) = \frac{\mathbf{p}_j(t) - \mathbf{p}_j(t - \Delta t)}{\Delta t}, \qquad \Delta t = \frac{k}{f}, \quad k \in \{3, 2, 1\}.
```

---

## 2. Carrier Feasible Escape Velocity Set

From the carrier's current velocity $`\mathbf{v}_c`$, we build a uniform 2D grid of candidate carry velocities $`\mathbf{u} \in \mathbb{R}^2`$ (spacing $`\Delta u`$) that satisfy both maximum carrying speed and steering acceleration over horizon $`T_{\text{steer}}`$:

```math
\mathcal{U}_{\text{carry}} = \left\{ \mathbf{u} \in (\Delta u\,\mathbb{Z})^2 \;\middle|\; \|\mathbf{u}\| \le v_{c,\max} \;\text{ and }\; \|\mathbf{u} - \mathbf{v}_c\| \le a_{c,\max}\, T_{\text{steer}} \right\}.
```

Setting `carrier_accel_mps2=None` removes the steering constraint and reduces $`\mathcal{U}_{\text{carry}}`$ to the origin-centered disk $`\|\mathbf{u}\| \le v_{c,\max}`$.

---

## 3. Acceleration-Buffered Velocity Obstacles

Over time horizon $`T`$ sampled at $`K`$ discrete steps $`t_k = (k / K)\,T`$ ($`k = 1, \dots, K`$), defender $`i`$ at $`(\mathbf{p}_i, \mathbf{v}_i)`$ has reaction delay $`\tau`$, capture radius $`r_0`$, acceleration $`a_{\max}`$, and top speed $`v_{\max}`$. Defender $`i`$ closes carrier velocity $`\mathbf{u} \in \mathcal{U}_{\text{carry}}`$ (written $`\mathbf{u} \in \mathrm{VO}_i^T`$) if there exists $`t \in \{t_1, \dots, t_K\}`$ satisfying both the kinematic capture bound and the physical top-speed cap:

```math
\| (\mathbf{p}_c + \mathbf{u}\,t) - (\mathbf{p}_i + \mathbf{v}_i\,t) \| \le r_0 + \frac{1}{2} a_{\max} \max(0, t - \tau)^2,
```

```math
\| (\mathbf{p}_c + \mathbf{u}\,t) - \mathbf{p}_i \| \le r_0 + v_{\max}\,t.
```

---

## 4. Touchline as the 11th Defender

The pitch boundary is modelled as an additional agent $`b`$ covering any escape velocity whose endpoint exits the pitch within $`T`$:

```math
\mathcal{C}_b = \left\{ \mathbf{u} \in \mathcal{U}_{\text{carry}} \;\middle|\; |p_{c,x} + u_x T| > \frac{L}{2} \;\text{ or }\; |p_{c,y} + u_y T| > \frac{W}{2} \right\}.
```

PressCone reports both total closure (defenders plus touchline) and in-bounds-only defender closure (evaluating defenders strictly on $`\mathcal{U}_{\text{carry}} \setminus \mathcal{C}_b`$), so sideline proximity is never mistaken for defensive effort.

---

## 5. Pass-Ray Unification

A candidate pass to teammate $`k`$ at $`\mathbf{p}_k`$ (optionally led by teammate velocity $`\mathbf{v}_k`$) travels at constant ball speed $`v_{\text{pass}}`$ over flight time:

```math
T_k = \mathrm{clip}\!\left(\frac{\|\mathbf{p}_k - \mathbf{p}_c\|}{v_{\text{pass}}},\; 0.05,\; 3.0\right).
```

Sampling $`s \in \{1/K, \dots, 1\}`$ along the ball path $`\mathbf{p}_{\text{ball}}(s) = \mathbf{p}_c + s(\mathbf{p}_k - \mathbf{p}_c)`$ at $`t = s T_k`$, defender $`i`$ intercepts pass $`k`$ using the exact same two inequalities from Section 3.

---

## 6. Exact Linear-Time Shapley Attribution

Let $`\mathcal{A} = \{1, \dots, N, b\}`$ be the set of agents (defenders plus touchline), let $`\mathcal{C}_i \subseteq \mathcal{U}_{\text{carry}}`$ be the velocities closed by agent $`i`$, and define the coalition value function as the fraction of carry space closed by coalition $`S \subseteq \mathcal{A}`$:

```math
v(S) = \frac{1}{|\mathcal{U}_{\text{carry}}|} \left| \bigcup_{i \in S} \mathcal{C}_i \right|.
```

Because $`v(S)`$ is a sum of unweighted coverage games over individual grid points $`\mathbf{u}`$, the Shapley value is linear over $`\mathbf{u}`$ and admits an exact closed form with no exponential enumeration or Monte Carlo noise. Letting $`m(\mathbf{u})`$ be the number of agents covering $`\mathbf{u}`$, each covering agent earns $`1 / m(\mathbf{u})`$ at that point:

```math
\phi_i = \frac{1}{|\mathcal{U}_{\text{carry}}|} \sum_{\mathbf{u} \in \mathcal{C}_i} \frac{1}{m(\mathbf{u})}.
```

This satisfies exact efficiency ($`\sum_{i \in \mathcal{A}} \phi_i = v(\mathcal{A})`$) and decomposes cleanly into **unique lock** (exact leave-one-out drop when removing agent $`i`$) and **shared cover**:

```math
\phi_i^{\text{unique}} = \frac{1}{|\mathcal{U}_{\text{carry}}|} \sum_{\mathbf{u} \in \mathcal{C}_i,\; m(\mathbf{u}) = 1} 1, \qquad \phi_i^{\text{shared}} = \phi_i - \phi_i^{\text{unique}}.
```

---

## 7. Configurable Parameters (`PressConeConfig`)

All physics and grid defaults live in the frozen dataclass `presscone.PressConeConfig` (`src/presscone/core.py`) and can be overridden in any call:

```python
from presscone import PressConeConfig, press_cone

cfg = PressConeConfig(horizon_s=1.5, capture_radius_m=1.0)
res = press_cone(carrier_xy, carrier_v, def_xy, def_v, config=cfg)
```

| Parameter | Default | Meaning |
|---|---:|---|
| `horizon_s` | `1.2` s | Look-ahead horizon $`T`$ |
| `capture_radius_m` | `1.2` m | Defender reach / tackle radius $`r_0`$ |
| `reaction_delay_s` | `0.2` s | Defender reaction latency $`\tau`$ before accelerating |
| `def_accel_mps2` | `4.0` m/s² | Defender maximum acceleration $`a_{\max}`$ |
| `def_vmax_mps` | `8.5` m/s | Defender physical top speed $`v_{\max}`$ |
| `carrier_vmax_mps` | `6.5` m/s | Carrier maximum dribbling speed $`v_{c,\max}`$ |
| `carrier_accel_mps2` | `4.5` m/s² | Carrier steering acceleration $`a_{c,\max}`$ (`None` disables) |
| `carrier_steer_horizon_s` | `0.8` s | Carrier steering window $`T_{\text{steer}}`$ |
| `pass_speed_mps` | `15.0` m/s | Flat pass speed $`v_{\text{pass}}`$ |
| `n_time_steps` | `16` | Discrete time samples $`K`$ along $`[0, T]`$ |
| `grid_step_mps` | `0.35` m/s | Velocity-space grid spacing $`\Delta u`$ |
| `include_boundary` | `True` | Include the touchline as an 11th defender |
| `pitch_length`, `pitch_width` | `105.0`, `68.0` m | Pitch dimensions (auto-read from SkillCorner/`kloppy` metadata) |
