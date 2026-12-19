# PressCone: A Velocity-Space Model for Collective Pressing and Individual Attribution

*SkillCorner × PySport Analytics Cup 2.0 (Football)* · **[Watch the 3-minute video](https://youtu.be/nK204V0h0wE)**

## Introduction

Pressing is fundamental to modern football, yet measuring how defenders work together remains hard. A carrier receives the ball. One defender closes down the forward carry while a teammate cuts off the passing lane without ever making a tackle. With both options gone, the carrier plays backwards.

Standard pressing stats miss half that play. Distance to the nearest defender ignores closing momentum, supporting runners, and cover shadows, while broad pressure labels group very different traps together. A coach wants two direct answers: **how much did the press take away, and who deserves the credit?**

PressCone answers both from any tracking frame, with no training data. It measures how much a press limits a ball carrier’s freedom to carry or pass, separates defender effort from the help of the touchline, and shares credit fairly across every defender involved—even when their coverage overlaps.

## Methods

Machine learning can learn patterns from large football datasets, but it brings two practical limits here:

1. It needs large volumes of clean, labelled tracking data.
2. It is hard for coaches to interpret or test in "what-if" scenarios.

With twenty matches of open tracking data—and a need for a tool a coach can inspect and adjust—PressCone uses physics and cooperative game theory instead. It needs zero training data and runs in under a millisecond per frame.

PressCone adapts velocity obstacles from robotics to football tracking data. Starting from the ball carrier’s movement (using only past frames), we map every carry—each combination of speed and direction—the player can realistically reach next. Each defender reacts and accelerates within realistic limits, carving out a cone of carries they can intercept. The same reach test checks every passing lane, and the touchline acts as an eleventh defender by taking away any carry that runs out of bounds.

When defenders overlap, they split the credit. If two defenders can both stop the same carry, each gets half; if three cover it, each gets a third. Summing those shares across every carry gives exact Shapley values from cooperative game theory. Every defender’s share, plus the touchline, adds up cleanly to the total press while separating routes closed alone from shared cover.

![Pitch snapshot, carrier velocity-space escape dial, and exact Shapley pressing credit on a real A-League press](figures/fig1_presscone.png)
*Fig. 1 — Pitch snapshot, carrier escape options, and Shapley credit split on a real A-League press (Marco Tilio, Match 2006229).*

## Results

Across all twenty A-League matches in the official SkillCorner open dataset, we compared completed passes that SkillCorner rated under the exact same medium-pressure label. When PressCone showed room to carry and an open forward pass, under 9% went backwards. When PressCone showed little room and every forward lane blocked, nearly 29% went backwards—over three times as many backpasses under the same pressure rating. Across those tight presses, supporting defenders and the touchline accounted for a third of the carry options closed.

Across all completed passes with zero machine learning, PressCone ranked forced backward passes ahead of nearest-defender distance, static circles, and standard pressure flags, while shifted-defender placebos collapsed to chance. Because PressCone relies only on the carrier and nearby active defenders, over 96% of open-play receptions had every active contributor visible to the broadcast camera.

![Backpass rate under matched medium pressure and average Shapley credit split across 20 A-League matches](figures/fig2_validation.png)
*Fig. 2 — Left: Backpass rate under matched SkillCorner medium pressure across all 20 A-League matches. Right: Average Shapley credit share across the 151 tight-press plays.*

## Conclusion

PressCone is a lightweight, open-source building block for clubs and data providers. Event feeds gain continuous closure and support credit, scouts can recognise off-ball pressers who shut down routes without tackling, and analysts can separate coordinated traps from redundant overlap. Because the model is pure physics, coaches can also test pressing angles: on a real A-League press, angling one defender’s run inward at the same speed lifts closure from 67% to 90% and seals every forward carry using the touchline.

The main limitation is that a short kinematic snapshot estimates which routes stay physically open, not which route a player will choose. It also assumes flat passes and ignores body-orientation turn costs—bringing 3D body pose into the carrier’s reachable movement is a natural next step.

## Quickstart & Reproduction

Install the lightweight core package (`numpy`, `pandas`, `pyarrow`, `matplotlib` — zero ML dependencies):

```bash
pip install -e .
```

Run on NumPy arrays or a `kloppy` tracking dataset:

```python
from presscone import press_cone, press_cone_from_kloppy

res = press_cone(carrier_xy, carrier_v, def_xy, def_v, passes_xy=passes_xy)
out = press_cone_from_kloppy(kloppy_dataset, frame_id=3749, carrier_id="159941")
out.print_summary()
out.plot()
```

Explore real SkillCorner plays in [`examples/presscone_quickstart.ipynb`](examples/presscone_quickstart.ipynb), or see [`docs/METHODS.md`](docs/METHODS.md) for full equations, configurable defaults, and 20-match validation tables. Run tests and reproduce the evaluation and figures (official SkillCorner data downloads automatically):

```bash
pip install -e ".[dev]"
pytest -q
python scripts/evaluate.py && python scripts/make_figures.py
```
