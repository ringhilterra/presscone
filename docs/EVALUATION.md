# PressCone: 20-Match Validation Results

All results below are reproducible via `python scripts/evaluate.py` across all **20** official SkillCorner A-League 2024/25 open-data matches (**14,944** open-play pre-contact receptions with $`d_{\min} > 1.5\,\text{m}`$; **11,094** completed passes). For the mathematical formulation and `PressConeConfig` defaults, see [METHODS.md](METHODS.md).

---

## 1. Matched Medium-Pressure Test (`sk_pressure == 2`, forward option present)

A forward option is a SkillCorner passing option active at reception whose receiver is more than 2 m ahead of the carrier along the attacking axis. Both the raw JSONL loader and the tracking cache use float32 coordinates before velocity estimation.

| Situation | Backpasses / Completed | Backpass Rate (95% Wilson CI) | Matches |
|---|---:|---:|---:|
| Room to carry (`closure <= 20%`) + open forward pass | 10 / 116 | **8.6%** (`4.7%-15.1%`) | 20 / 20 |
| Little room (`closure > 80%`) + all forward lanes blocked | 43 / 151 | **28.5%** (`21.9%-36.1%`) | 20 / 20 |
| **Relative lift under identical SkillCorner label** | - | **3.30x** (`+19.9 pp`) | - |

Across those 151 tight-press situations, the average Shapley share of closed carries is **67.3%** leading defender, **17.9%** supporting defenders, and **14.8%** touchline (**32.7%** beyond the leading presser).

---

## 2. Closure-Quintile Dose-Response (All 11,094 Completed Passes)

| Carry Closure Bin | Backpasses / Total | Backpass Rate (95% Wilson CI) |
|---|---:|---:|
| `0-20%` | 401 / 4,458 | **9.0%** (`8.2%-9.9%`) |
| `20-40%` | 296 / 1,576 | **18.8%** (`16.9%-20.8%`) |
| `40-60%` | 422 / 1,768 | **23.9%** (`21.9%-25.9%`) |
| `60-80%` | 512 / 1,787 | **28.7%** (`26.6%-30.8%`) |
| `80-100%` | 437 / 1,505 | **29.0%** (`26.8%-31.4%`) |

---

## 3. Univariate Rank AUROC (Forced Backward Pass, Match-Clustered 95% CI)

| Predictor | AUROC | 95% Match-Clustered CI |
|---|---:|---:|
| **PressCone (`carry_closure_total`)** | **0.665** | `[0.646, 0.685]` |
| Nearest-defender distance (`-d_min`) | 0.647 | `[0.625, 0.668]` |
| SkillCorner pressure flag | 0.619 | `[0.601, 0.638]` |
| Static `1.3 m` defender disks | 0.614 | `[0.595, 0.632]` |
| Circular-shift defender placebo (in-bounds) | 0.482 | `[0.472, 0.493]` |

The placebo pairs each carrier with defenders 50 eligible receptions later in the same match, wrapping around at the end. The SkillCorner pressure flag is available for 10,628 completed passes. The other predictors cover all 11,094.

---

## 4. Broadcast Camera Visibility Audit (All 14,944 Receptions)

- **Carrier + every active PressCone defender camera-detected:** **96.6%**
- **All 10 outfield defenders camera-detected:** **17.5%**
