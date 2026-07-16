# Replication package — Mixed keying and content-derived priors for short forced-choice preference onboarding

Deterministic replication code for the Thurstonian-IRT simulation study
*"Mixed Keying and Content-Derived Priors for Short Forced-Choice Preference
Onboarding: A Thurstonian-IRT Simulation Study"* (under review at *Behavior
Research Methods*).

This package reproduces every number, table, and figure in the paper from source.
The study is pure simulation: **no human participants, no model training, no
external data.**

## Layout

| Path | Role |
|---|---|
| `sim/study/tirt_study.py` | The ADEMP study driver. Runs EXP1, EXP1b, EXP2, EXP2b, EXP2c, EXP3, EXP4, EXP5 and writes the result JSONs to `results/tirt_study/`. |
| `sim/study/make_figures.py` | Renders the figures from the result JSONs to `figures/A/`, as both 300-dpi PNG and vector PDF. Reads only the JSONs; produces no new numbers. |
| `sim/study/nuts_validation.py` | NUTS cross-check of the Laplace–Gaussian posterior across the at-risk cells (standard-normal short-k; miscalibrated k=5). Re-fits 6 users/cell with NUTS (4 chains); writes `results/tirt_study/exp_nuts_validation.json`. |
| `sim/poc/tirt_recovery_poc.py` | Proof-of-concept Laplace recovery harness; its NUTS cross-check re-fits 6 users at k=5 under the calibrated informative prior with PyMC/NUTS and prints (does not write) the max posterior-mean gap, posterior-SD gap, and R-hat. |
| `sim/poc/tirt_recovery_poc_v2.py` | Second proof-of-concept round: mixed- vs. equally-keyed trait-correlation recovery, and the content-derived prior's efficiency and 95% CI coverage rescue gates. Prints a gate summary; writes nothing. |
| `results/tirt_study/exp*.json` | Recorded ground-truth outputs (see mapping below). |
| `figures/A/fig*.{png,pdf}` | Final figures: 300-dpi PNG and vector PDF. |

## Figures → JSONs → code

| Figure | JSON | Producing function |
|---|---|---|
| `fig1_identification` | `exp1_identification.json` | `exp1_identification()` |
| (noise sweep, in text) | `exp1b_noise.json` | `exp1_noise()` |
| `fig2_keying` | `exp2_keying.json` | `exp2_keying()` |
| `fig2b_prior_scale` | `exp2b_prior_scale.json` | `exp2_prior_scale()` |
| (K-generality, in text) | `exp2c_K_generality.json` | `exp2_K_generality()` |
| `fig3_efficiency` | `exp3_efficiency.json` | `exp3_efficiency()` |
| `fig4_calibration` | `exp4_calibration.json` | `exp4_calibration()` |
| `fig5_content_prior` | `exp5_content_prior.json` | `exp5_content_prior()` |
| (NUTS validation, in text) | `exp_nuts_validation.json` | `nuts_validation.py` `main()` |

## Run

```bash
uv sync                                  # pinned environment (see below)
uv run python sim/study/tirt_study.py    # -> results/tirt_study/*.json
uv run python sim/study/make_figures.py  # -> figures/A/*.png, *.pdf
# optional shape spot-check (needs pymc/arviz, prints to stdout, writes nothing):
uv run --extra nuts python sim/poc/tirt_recovery_poc.py
# NUTS validation across the at-risk cells (needs the `nuts` extra; writes exp_nuts_validation.json):
uv run --extra nuts python sim/study/nuts_validation.py
```

The study driver and figure script use only `numpy`, `scipy`, and `matplotlib`.
The NUTS cross-checks additionally need `pymc` and `arviz` (the `nuts` extra).

## Software manifest

- python 3.12.13 (requires-python `>=3.12`)
- numpy 2.4.6 (`>=2.0`)
- scipy 1.18.0 (`>=1.13`)
- matplotlib 3.10.9 (`>=3.9,<3.11`)
- pymc 6.0.1 (`==6.0.1`) — NUTS cross-checks only (`nuts` extra)
- arviz 1.1.0 (`==1.1.0`) — NUTS cross-checks only (`nuts` extra)

Exact pins are committed in `uv.lock`; `uv sync` reproduces them exactly. `pymc`
and `arviz` are pinned to exact versions rather than open floors because an
unbounded lower bound resolves to a pymc/arviz pair whose import chain is broken.

## Seed manifest

All randomness derives from a single base seed `SEED = 20260531` in
`sim/study/tirt_study.py`, offset per experiment so each cell is independent and
deterministic:

| Experiment | M (users/cell) | User-draw RNG | Item-bank RNG |
|---|---|---|---|
| EXP1 identification | 500 | `default_rng(SEED+1)` | `default_rng(SEED+10+K)` per K |
| EXP1b noise sweep | 500 | `default_rng(SEED+11)` | `default_rng(SEED+33)` |
| EXP2 keying | 600 | `default_rng(SEED+2)` | `default_rng(SEED+50+round(100*agree_frac))`; bootstrap SE seed `SEED+round(100*agree_frac)` |
| EXP2b prior-scale sweep | 600 | `default_rng(SEED+6)` | `default_rng(SEED+60)`; bootstrap SE seed `SEED+round(10*c)` |
| EXP2c K-generality | 600 | `default_rng(SEED+77)` per K | `default_rng(SEED+770+round(100*agree_frac))` |
| EXP3 efficiency | 600 | `default_rng(SEED+3)` | `default_rng(SEED+70)` |
| EXP4 calibration | 600 | `default_rng(SEED+4)` | `default_rng(SEED+90)` |
| EXP5 content prior | 600 | `default_rng(SEED+5)` | catalog drawn within the same generator |
| NUTS validation | 6/cell | `default_rng(SEED+4)` (reuses EXP4 users) | `default_rng(SEED+90)` (reuses EXP4 bank); per-fit NUTS seed `SEED+100*cell_idx+user` |

Note on EXP1 vs EXP1b: both report the standard-normal-prior, six-trait, k=5
quantity, but they draw independent item banks (`SEED+10+K` vs `SEED+33`), so the
value appears as 0.904 (EXP1) and 0.87 (EXP1b) — sampling variation across bank
draws (Monte Carlo SE ~0.015), not an inconsistency.

## Reproducibility notes

- The Laplace–MAP posterior is unimodal by log-concavity at every length, prior
  scale, and miscalibration level. Beyond that analytic guarantee,
  `sim/study/nuts_validation.py` cross-checks the at-risk regimes with NUTS
  (4 chains, 6 users/cell): across the standard-normal short-k cells (k=1,3,5) and
  the moderately/severely miscalibrated k=5 cells, the chains converge (max R-hat
  1.005) and the Laplace–Gaussian posterior matches the sampler to within a 0.11
  posterior-mean gap and a 0.04 posterior-SD gap.
- The equal-keying correlation artifact is resolved empirically by
  `exp2_prior_scale()`, which re-scores the equally keyed, independent-trait cell
  under priors `N(0, c^2 I)` for `c in {0.5,1,2,5,10,50}`: the recovered
  off-diagonal runs −0.198 (c=0.5) → −0.192 (c=1, near −1/(K−1)) → +0.671 (c=50)
  while θ-RMSE degrades 0.62 → 6.65, confirming the sign is prior-set and that no
  prior scale recovers the truth from an equally keyed bank.
