"""NUTS cross-check of the Laplace-Gaussian posterior in the at-risk regimes.

Section 3.4 of the manuscript relies on an analytic log-concavity guarantee that
the posterior is unimodal at every length, prior scale, and miscalibration level,
and spot-checks the Laplace approximation against a gold-standard sampler (NUTS)
only at the k=5 calibrated-prior cell. This script closes that gap: it re-fits a
small subset of users with BOTH Laplace-MAP and PyMC/NUTS in exactly the regimes
flagged as most at risk for a Gaussian approximation —

  * standard-normal (flat) prior at the shortest lengths k in {1, 3, 5}
    (the EXP1 / EXP3 baseline regime), and
  * the overconfident miscalibrated priors at k=5 (the EXP4 regime where the
    coverage diagnostic lives), moderate and severe,

with the calibrated k=5 cell kept as a regression anchor. For each user it reports
the max-over-coordinates posterior-mean gap, posterior-SD gap, and the NUTS
potential-scale-reduction statistic (R-hat). Data, item bank, and priors are the
*same* generating mechanisms (and rng seeds) as EXP1/EXP4, so this validates the
actual study cells, not a toy.

Run (needs the `nuts` extra: `uv sync --extra nuts`):
    uv run --extra nuts python sim/study/nuts_validation.py
Writes results/tirt_study/exp_nuts_validation.json (and prints a summary).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

# reuse the study's exact machinery so the comparison is apples-to-apples
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tirt_study import (  # noqa: E402
    PROBIT_SCALE,
    SEED,
    build_bank,
    laplace_fit,
    reps_for,
    simulate_responses,
    simulate_users,
)

OUTDIR = "results/tirt_study"
K = 6
RHO = 0.3
AGREE = 0.5          # mixed-keyed bank, as in EXP1 and EXP4
K_MAX = 12           # EXP4 bank length
M_POOL = 600         # draw the same population as EXP4, then take the first N_USERS
N_USERS = 6          # users fit per cell (matches the original PoC subset)
DRAWS = 1000
TUNE = 1000
CHAINS = 4

# (cell name, k, prior label). Prior labels mirror exp4_calibration() exactly.
CELLS = [
    ("standard_normal_k1", 1, "flat"),
    ("standard_normal_k3", 3, "flat"),
    ("standard_normal_k5", 5, "flat"),
    ("calibrated_k5", 5, "calibrated"),
    ("miscal_moderate_k5", 5, "miscal_moderate"),
    ("miscal_severe_k5", 5, "miscal_severe"),
]

# prior precision scalar c (pprec = c*I) and the matching NUTS prior sigma = 1/sqrt(c)
GOOD_ACC = 0.4
PRIOR_PREC = {
    "flat": 1.0,
    "calibrated": 1.0 / GOOD_ACC ** 2,   # 6.25  -> sigma 0.40
    "miscal_moderate": 1.0 / 0.25,       # 4.0   -> sigma 0.50 (claims tight)
    "miscal_severe": 1.0 / 0.25,         # 4.0   -> sigma 0.50 (claims tight)
}


def _build_data():
    """Reproduce EXP4's bank, users, responses, and prior-mean noise (same rng
    order and seeds), so the validated cells are a subset of the study's cells."""
    D = build_bank(K, AGREE, reps_for(K, K_MAX), np.random.default_rng(SEED + 90))
    rng = np.random.default_rng(SEED + 4)               # EXP4 user/response rng
    theta, _ = simulate_users(M_POOL, K, RHO, rng)
    y = simulate_responses(theta, D, rng)
    # EXP4 prior-mean perturbations, drawn in the same order:
    noise = {
        "calibrated": rng.normal(0, GOOD_ACC, (M_POOL, K)),
        "miscal_moderate": rng.normal(0, 0.7, (M_POOL, K)),
        "miscal_severe": rng.normal(0, 1.0, (M_POOL, K)),
    }
    return D, theta, y, noise


def _prior_mean(label, m, theta, noise):
    if label == "flat":
        return np.zeros(K)
    return theta[m] + noise[label][m]


def _nuts_fit(y_k, D_k, prior_mean, prior_sigma, seed):
    import pymc as pm
    import pytensor.tensor as pt

    with pm.Model():
        theta = pm.Normal("theta", mu=prior_mean, sigma=prior_sigma, shape=K)
        z = pt.dot(D_k, theta) / PROBIT_SCALE
        p = pm.math.invprobit(z)                        # Phi(z)
        pm.Bernoulli("obs", p=p, observed=y_k)
        idata = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, cores=1,
                          target_accept=0.9, random_seed=seed, progressbar=False)
    import arviz as az
    post = idata.posterior["theta"].stack(s=("chain", "draw")).values  # (K, N)
    return post.mean(axis=1), post.std(axis=1), float(az.rhat(idata)["theta"].values.max())


def main():
    try:
        import pymc  # noqa: F401
    except Exception as e:  # pragma: no cover
        print(f"[nuts] SKIPPED: pymc/arviz not importable ({e}). "
              f"Run `uv sync --extra nuts` first.")
        return

    os.makedirs(OUTDIR, exist_ok=True)
    D, theta, y, noise = _build_data()

    out = {
        "K": K, "rho": RHO, "agree_frac": AGREE, "n_users": N_USERS,
        "draws": DRAWS, "tune": TUNE, "chains": CHAINS,
        "seed_users": SEED + 4, "seed_bank": SEED + 90,
        "note": "Laplace-Gaussian vs PyMC/NUTS on a subset of the EXP1/EXP4 cells; "
                "gaps are max over the K coordinates.",
        "cells": [],
    }

    for ci, (name, k, label) in enumerate(CELLS):
        c = PRIOR_PREC[label]
        pprec = c * np.eye(K)
        prior_sigma = 1.0 / np.sqrt(c)
        D_k = D[:k]
        rows = []
        for m in range(N_USERS):
            pmean = _prior_mean(label, m, theta, noise)
            yk = y[m, :k].astype(int)
            th_lap, cov_lap = laplace_fit(yk, D_k, pmean, pprec)
            sd_lap = np.sqrt(np.diag(cov_lap))
            mean_mc, sd_mc, rhat = _nuts_fit(
                yk.astype(float), D_k, pmean, prior_sigma, seed=SEED + 100 * ci + m)
            rows.append({
                "user": m,
                "max_abs_mean_gap": float(np.max(np.abs(mean_mc - th_lap))),
                "max_abs_sd_gap": float(np.max(np.abs(sd_mc - sd_lap))),
                "max_rhat": rhat,
            })
        agg = {
            "cell": name, "k": k, "prior": label, "prior_sigma": float(prior_sigma),
            "max_abs_mean_gap": max(r["max_abs_mean_gap"] for r in rows),
            "max_abs_sd_gap": max(r["max_abs_sd_gap"] for r in rows),
            "max_rhat": max(r["max_rhat"] for r in rows),
            "mean_abs_mean_gap": float(np.mean([r["max_abs_mean_gap"] for r in rows])),
            "mean_abs_sd_gap": float(np.mean([r["max_abs_sd_gap"] for r in rows])),
            "rows": rows,
        }
        out["cells"].append(agg)
        print(f"[nuts] {name:22s} k={k} prior={label:16s} "
              f"max|dmean|={agg['max_abs_mean_gap']:.3f} "
              f"max|dsd|={agg['max_abs_sd_gap']:.3f} "
              f"max_rhat={agg['max_rhat']:.3f}")

    out["summary"] = {
        "max_abs_mean_gap_overall": max(c["max_abs_mean_gap"] for c in out["cells"]),
        "max_abs_sd_gap_overall": max(c["max_abs_sd_gap"] for c in out["cells"]),
        "max_rhat_overall": max(c["max_rhat"] for c in out["cells"]),
    }
    path = os.path.join(OUTDIR, "exp_nuts_validation.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    s = out["summary"]
    print(f"[nuts] OVERALL  max|dmean|={s['max_abs_mean_gap_overall']:.3f}  "
          f"max|dsd|={s['max_abs_sd_gap_overall']:.3f}  "
          f"max_rhat={s['max_rhat_overall']:.3f}")
    print(f"[nuts] wrote {path}")


if __name__ == "__main__":
    main()
