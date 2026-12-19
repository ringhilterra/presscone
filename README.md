# PressCone: A Velocity-Space Model for Collective Pressing and Individual Attribution

*SkillCorner x PySport Analytics Cup 2.0 (Football)* | **[Watch the 3-minute video](https://youtu.be/nK204V0h0wE)**

## Introduction

Pressing is fundamental to modern football, yet measuring how defenders work together remains difficult. A ball carrier receives a pass. One defender closes down the forward carry while a teammate cuts off the passing lane without ever making a tackle. With both options gone, the carrier plays backwards.

Standard pressing stats miss half of that play. Distance to the nearest defender ignores closing momentum, supporting runners, and cover shadows, while broad pressure labels group very different situations together. Coaches want two direct answers: **how much did the press take away, and who deserves the credit?**

PressCone answers both from any tracking frame without training a machine learning model. It measures how much a press limits a ball carrier's freedom to carry or pass, accounts for the touchline separately, and shares credit across every defender involved, even when their coverage overlaps.

## Methods

Machine learning can learn patterns from large football datasets, but it has two practical limitations here:

1. It requires large amounts of clean, labeled tracking data.
2. It is hard for coaches to interpret or test in "what-if" scenarios.

Because we only have twenty matches of open tracking data, and because coaches need a tool they can inspect and adjust, PressCone uses physics and cooperative game theory instead. It needs no training data and runs in under a millisecond per frame.

PressCone adapts velocity obstacles from robotics to football tracking data. Starting from the ball carrier's current movement (using only past frames), we sample the possible carries (combinations of speed and direction) the player can realistically reach next. Each defender reacts and accelerates within realistic speed limits, closing off a cone of carries they can intercept. We apply the same reach test to open passing lanes, and treat the touchline as an eleventh defender by taking away any carry that runs out of bounds.

When defenders overlap, they split the credit. If two defenders can both stop the same carry, each gets half. If three cover it, each gets a third. Summing those shares across every carry gives exact Shapley values from cooperative game theory. Every defender's share, plus the touchline, adds up to total closure while separating routes closed alone from shared cover.

![Pitch snapshot, carrier velocity-space escape dial, and exact Shapley pressing credit on a real A-League press](figures/fig1_presscone.png)
*Fig. 1 - Pitch snapshot, carrier escape options, and Shapley credit split on a real A-League press (Marco Tilio, Match 2006229).*

## Results

Across all twenty A-League matches in the official SkillCorner open dataset, we compared completed passes that SkillCorner labeled under the same medium-pressure rating. When PressCone showed room to carry and an open forward pass, under 9% went backwards. When PressCone showed little room and every forward lane blocked, nearly 29% went backwards, over three times as many backpasses under the same pressure label. Across those tight presses, supporting defenders and the touchline accounted for a third of the carry options closed.

![Backpass rate under matched medium pressure and average Shapley credit split across 20 A-League matches](figures/fig2_validation.png)
*Fig. 2 - Left: Backpass rate under SkillCorner's medium-pressure label across all 20 A-League matches. Right: Average Shapley credit share across the 151 tight-press plays.*

Across all 11,094 completed passes in the twenty matches, PressCone separated forced backward passes better than nearest-defender distance, static circles, and SkillCorner's pressure flag, while shifted-defender placebos dropped to chance. Because PressCone only depends on the carrier and nearby active defenders, over 96% of open-play receptions had every active contributor visible to the broadcast camera (full tables in [`docs/EVALUATION.md`](docs/EVALUATION.md)).

## Conclusion

PressCone opens up several practical football applications. Event feeds gain continuous closure and support credit, scouts can credit off-ball pressers who shut down routes without tackling, and analysts can separate coordinated traps from redundant overlap. Coaches can also test different pressing angles, seeing how angling a defender's closing run inward at the same speed uses the touchline to shut down open inside lanes.

A current limitation is that a single freeze-frame estimates which routes stay physically open, not which option a player will see or choose. It also assumes flat passes and does not account for body orientation or turn costs. Incorporating 3D body pose into the carrier's reachable movement and defender reaction times would be a great next step.

## Quickstart & Reproduction

Install the package (`numpy`, `pandas`, `pyarrow`, `matplotlib`):

```bash
pip install -e .
```

Run directly on NumPy arrays (copy-paste ready):

```python
import numpy as np
from presscone import press_cone

res = press_cone(
    carrier_xy=np.array([15.0, -32.2]), carrier_v=np.array([0.8, -0.4]),
    def_xy=np.array([[18.2, -30.2], [11.5, -28.8]]),
    def_v=np.array([[-2.8, -1.6], [1.4, -2.2]]),
    passes_xy=np.array([[22.0, -16.0], [6.5, -30.5]]),
)
print(f"Closed: {res.carry_closure_total:.1%}", res.shapley_defenders.round(3), round(res.shapley_boundary, 3))
```

If you also use `kloppy` (optional: `pip install kloppy`), pass any `TrackingDataset` straight into `press_cone_from_kloppy(dataset, frame_id=...)`. Walk through real SkillCorner plays (including `kloppy`) in [`examples/presscone_quickstart.ipynb`](examples/presscone_quickstart.ipynb), see [`docs/METHODS.md`](docs/METHODS.md) for equations and configurable defaults, or see [`docs/EVALUATION.md`](docs/EVALUATION.md) for full 20-match validation tables.

Run tests and reproduce the evaluation and figures (official SkillCorner data downloads automatically):

```bash
pip install -e ".[dev]"
pytest -q
python scripts/evaluate.py && python scripts/make_figures.py
```
