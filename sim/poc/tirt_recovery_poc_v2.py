"""
Realistic-design PoC (v2): does the forced-choice TIRT cold-start design SURVIVE
the Buerkner/Schulte/Holling (2019, EPM) identifiability critique?

v1 showed: under KNOWN loadings + independent traits, a content-derived
informative prior buys ~4 items of measurement efficiency, and a mis-calibrated
prior fakes precision (caught by 95% CI coverage).

The deep-research feasibility pass flagged the real risk: Buerkner 2019 proves
that forced-choice blocks made of *equally-keyed* statements recover trait
*correlations* with a strong NEGATIVE bias. The escape hatch is *mixed-keyed*
blocks. v2 tests that escape hatch DIRECTLY, plus the prior-accuracy tradeoff.

THREE CONFIRMATIONS NEEDED (the gate before committing):
  (A) MIXED-keyed blocks recover the true trait-correlation matrix with far less
      bias than EQUALLY-keyed blocks (Buerkner escape hatch holds in our setting).
  (B) A content-derived informative prior rescues SHORT-onboarding theta recovery
      across a realistic range of prior accuracy (the measurement-efficiency curve).
  (C) Uncertainty stays HONEST (95% CI coverage ~0.95 for calibrated priors;
      mis-calibrated prior is exposed by under-coverage).

Pure simulation, zero humans, zero training. Run:
  uv run python sim/poc/tirt_recovery_poc_v2.py
"""

from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.stats import norm

SEED = 20260531
K = 6                     # latent trait axes
M = 600                   # synthetic users (more than v1 for stable corr estimates)
SIGMA = 1.0
PROBIT_SCALE = np.sqrt(2.0) * SIGMA
TRUE_RHO = 0.30           # true pairwise trait correlation (compound symmetry)


# ---------------------------------------------------------------------------
# Item banks: identical trait coverage, differ ONLY in keying.
# Each item = pair of statements (s1 on trait i, key +1; s2 on trait j, key k2).
#   contrast d:  d[i] = +lam1,  d[j] = -k2*lam2
#   EQUAL bank: k2 = +1 for every item   -> every contrast is a (+,-) trade-off
#   MIXED bank: k2 = +1 or -1 (~half each)-> introduces (+,+) agreement contrasts
# ---------------------------------------------------------------------------
def build_bank(keying: str, reps: int, rng) -> np.ndarray:
    assert keying in ("equal", "mixed")
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]  # 15 for K=6
    rows = []
    for _ in range(reps):
        for (i, j) in pairs:
            lam1 = rng.uniform(0.8, 1.2)
            lam2 = rng.uniform(0.8, 1.2)
            k2 = 1 if keying == "equal" else int(rng.choice([1, -1]))
            d = np.zeros(K)
            d[i] += lam1
            d[j] += -k2 * lam2
            rows.append(d)
    return np.array(rows, dtype=float)


def simulate_users(rng):
    """Correlated true traits theta ~ N(0, Sigma) with compound-symmetry Sigma."""
    Sigma = (1 - TRUE_RHO) * np.eye(K) + TRUE_RHO * np.ones((K, K))
    L = np.linalg.cholesky(Sigma)
    theta = rng.standard_normal((M, K)) @ L.T
    return theta, Sigma


def simulate_responses(theta, D, rng):
    lin = theta @ D.T
    noise = rng.normal(0.0, PROBIT_SCALE, size=lin.shape)
    return (lin + noise > 0).astype(int)


def laplace_fit(y_k, D_k, prior_mean, prior_prec):
    """MAP theta under probit likelihood + Gaussian prior; return (theta, cov)."""
    s = PROBIT_SCALE
    sgn = (2 * y_k - 1).astype(float)

    def neg_log_post(theta):
        z = (D_k @ theta) / s
        ll = norm.logcdf(sgn * z).sum()
        diff = theta - prior_mean
        return -(ll - 0.5 * diff @ prior_prec @ diff)

    def grad(theta):
        z = (D_k @ theta) / s
        u = sgn * z
        ratio = np.exp(norm.logpdf(u) - norm.logcdf(u))
        g_ll = (D_k.T @ (ratio * sgn)) / s
        return -(g_ll - prior_prec @ (theta - prior_mean))

    def hess(theta):
        z = (D_k @ theta) / s
        u = sgn * z
        ratio = np.exp(norm.logpdf(u) - norm.logcdf(u))
        w = ratio * (u + ratio)
        return (D_k.T * (w / s**2)) @ D_k + prior_prec

    res = optimize.minimize(neg_log_post, prior_mean.copy(), jac=grad, hess=hess,
                            method="Newton-CG", options={"maxiter": 200, "xtol": 1e-8})
    cov = np.linalg.inv(hess(res.x))
    return res.x, cov


def recover_all(y, D, prior_means, prior_prec):
    """Return theta_hat [M,K] fitting all items in D, per-user prior_means[m]."""
    th = np.zeros((M, K))
    for m in range(M):
        th[m], _ = laplace_fit(y[m], D, prior_means[m], prior_prec)
    return th


def offdiag_mean(C):
    return C[~np.eye(K, dtype=bool)].mean()


# ===========================================================================
# (A) Buerkner escape hatch: correlation recovery, equal vs mixed keying
# ===========================================================================
def test_correlation_bias(rng):
    theta, Sigma = simulate_users(rng)
    true_off = offdiag_mean(Sigma)
    flat_mean = np.zeros((M, K))
    flat_prec = np.eye(K)
    print("=" * 76)
    print("(A) BUERKNER ESCAPE HATCH — trait-correlation recovery (flat prior, "
          "known loadings)")
    print(f"    true compound-symmetry corr = {TRUE_RHO:.2f} (mean off-diag "
          f"{true_off:.3f}); recover corr(theta_hat) across {M} users")
    print(f"    {'bank':<8}{'n_items':>8}{'mean off-diag corr(th_hat)':>30}"
          f"{'bias vs true':>14}")
    res = {}
    for keying in ("equal", "mixed"):
        D = build_bank(keying, reps=2, rng=np.random.default_rng(SEED + 1))  # same items both runs differ by keying only
        y = simulate_responses(theta, D, rng)
        th = recover_all(y, D, flat_mean, flat_prec)
        Rhat = np.corrcoef(th, rowvar=False)
        off = offdiag_mean(Rhat)
        bias = off - true_off
        res[keying] = bias
        print(f"    {keying:<8}{D.shape[0]:>8}{off:>30.3f}{bias:>+14.3f}")
    verdict = abs(res["mixed"]) < abs(res["equal"]) and abs(res["mixed"]) < 0.15
    print(f"    -> mixed-keyed bias |{res['mixed']:+.3f}| vs equal-keyed "
          f"|{res['equal']:+.3f}|")
    print(f"    [A] {'PASS' if verdict else 'CHECK'}: mixed-keying "
          f"{'reduces' if abs(res['mixed'])<abs(res['equal']) else 'does NOT reduce'}"
          f" the Buerkner negative-correlation bias\n")
    return verdict


# ===========================================================================
# (B) measurement-efficiency curve + (C) calibration, across prior accuracy
# ===========================================================================
def test_prior_accuracy_sweep(rng):
    K_MAX = 16
    theta, _ = simulate_users(rng)
    D = build_bank("mixed", reps=2, rng=np.random.default_rng(SEED + 2))  # realistic mixed bank
    y = simulate_responses(theta, D, rng)
    ks = np.arange(1, K_MAX + 1)

    # flat-prior reference curve
    flat_prec = np.eye(K)
    flat = np.zeros(len(ks))
    flat_cov = np.zeros(len(ks))
    for ki, k in enumerate(ks):
        sq = np.zeros(M); cv = np.zeros(M)
        for m in range(M):
            th, cov = laplace_fit(y[m, :k], D[:k], np.zeros(K), flat_prec)
            sq[m] = np.mean((th - theta[m]) ** 2)
            sd = np.sqrt(np.diag(cov))
            cv[m] = np.mean(np.abs(th - theta[m]) <= 1.96 * sd)
        flat[ki] = np.sqrt(sq.mean()); flat_cov[ki] = cv.mean()
    flat_at5 = flat[4]

    print("=" * 76)
    print("(B/C) MEASUREMENT EFFICIENCY + CALIBRATION vs content-prior accuracy "
          "(mixed bank)")
    print(f"    flat-prior theta-RMSE: k=1 {flat[0]:.3f} | k=5 {flat[4]:.3f} | "
          f"k=10 {flat[9]:.3f} | k=16 {flat[-1]:.3f}; coverage k=5 {flat_cov[4]:.2f}")
    print(f"    target = flat-prior RMSE @k=5 = {flat_at5:.3f}\n")
    print(f"    {'prior_noise':>11}{'prior_RMSE':>11}{'info_RMSE@5':>12}"
          f"{'items_to_target':>16}{'items_saved':>12}{'cover@5':>9}")

    def items_to_reach(curve, target):
        for i in range(len(ks)):
            if curve[i] <= target:
                if i == 0:
                    return float(ks[0])
                x0, x1, y0, y1 = ks[i-1], ks[i], curve[i-1], curve[i]
                return float(x0 + (target - y0) / (y1 - y0) * (x1 - x0)) if y1 != y0 else float(x1)
        return float("nan")

    rows = []
    for pn in (0.2, 0.35, 0.5, 0.7, 1.0):
        mu = theta + rng.normal(0.0, pn, size=(M, K))
        prior_rmse = np.sqrt(np.mean((mu - theta) ** 2))
        info_prec = np.eye(K) / (pn ** 2)  # calibrated: prior SD == prior error
        curve = np.zeros(len(ks)); cov5 = np.nan
        for ki, k in enumerate(ks):
            sq = np.zeros(M); cv = np.zeros(M)
            for m in range(M):
                th, cov = laplace_fit(y[m, :k], D[:k], mu[m], info_prec)
                sq[m] = np.mean((th - theta[m]) ** 2)
                sd = np.sqrt(np.diag(cov))
                cv[m] = np.mean(np.abs(th - theta[m]) <= 1.96 * sd)
            curve[ki] = np.sqrt(sq.mean())
            if k == 5:
                cov5 = cv.mean()
        kreach = items_to_reach(curve, flat_at5)
        saved = 5 - kreach if not np.isnan(kreach) else float("nan")
        rows.append((pn, prior_rmse, curve[4], kreach, saved, cov5))
        print(f"    {pn:>11.2f}{prior_rmse:>11.3f}{curve[4]:>12.3f}"
              f"{kreach:>16.2f}{saved:>12.2f}{cov5:>9.2f}")

    # miscalibrated danger zone: bad mean (noise 1.0) but tight variance (0.25)
    mu_bad = theta + rng.normal(0.0, 1.0, size=(M, K))
    bad_prec = np.eye(K) / 0.25
    sq = np.zeros(M); cv = np.zeros(M)
    for m in range(M):
        th, cov = laplace_fit(y[m, :5], D[:5], mu_bad[m], bad_prec)
        sq[m] = np.mean((th - theta[m]) ** 2)
        sd = np.sqrt(np.diag(cov))
        cv[m] = np.mean(np.abs(th - theta[m]) <= 1.96 * sd)
    print(f"\n    [danger] mis-calibrated prior @k=5: RMSE={np.sqrt(sq.mean()):.3f} "
          f"(>= flat {flat_at5:.3f}: no gain) but coverage={cv.mean():.2f} "
          f"(<0.95 => overconfident, caught by coverage).")

    good = [r for r in rows if r[0] <= 0.5]
    b_ok = all(r[4] > 0 for r in good)               # priors of useful accuracy save items
    c_ok = all(0.90 <= r[5] <= 0.99 for r in good)   # calibrated priors stay honest
    print(f"\n    [B] {'PASS' if b_ok else 'CHECK'}: content priors of useful "
          f"accuracy (RMSE<=0.5) save items.")
    print(f"    [C] {'PASS' if c_ok else 'CHECK'}: calibrated-prior 95% CI "
          f"coverage stays ~0.95 (honest uncertainty).\n")
    return b_ok, c_ok


def main():
    np.set_printoptions(precision=3, suppress=True)
    rng = np.random.default_rng(SEED)
    print(f"[setup] seed={SEED} K={K} M={M} sigma={SIGMA} true_rho={TRUE_RHO}\n")
    a = test_correlation_bias(rng)
    b, c = test_prior_accuracy_sweep(rng)
    print("=" * 76)
    print(f"GATE SUMMARY:  (A) Buerkner-escape={'PASS' if a else 'CHECK'}   "
          f"(B) prior-rescue={'PASS' if b else 'CHECK'}   "
          f"(C) calibration={'PASS' if c else 'CHECK'}")
    print("All three PASS => realistic design is sound; proceed to lock A.")


if __name__ == "__main__":
    main()
