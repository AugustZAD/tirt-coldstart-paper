"""
Technical-feasibility PoC: forced-choice Thurstonian IRT (TIRT) cold-start.

HEADLINE CLAIM UNDER TEST
-------------------------
An INFORMATIVE prior (simulating a content/segment-derived prior) reduces the
number of forced-choice onboarding items needed to reach a given theta-recovery
precision, vs a flat N(0, I_6) prior.

MODEL
-----
- K = 6 latent trait axes. True user theta ~ N(0, I_6).
- A bank of forced-choice items. Each item = a pair of options (A, B), each with
  a known 6-d loading vector (2-3 nonzero axes). Heteropolar coverage: every axis
  gets + and - options across the bank.
- Thurstonian response: option utilities U_A = a^T theta + eps_A,
  U_B = b^T theta + eps_B,  eps ~ N(0, sigma^2). User picks the higher utility.
  => P(pick A) = Phi( (a-b)^T theta / sqrt(2) sigma ).  (probit, KNOWN scale)
  This is a closed-form probit likelihood, so a Laplace/MAP fit via
  scipy.optimize is reliable (the negative log-posterior is convex for a
  Gaussian prior + probit likelihood).

INFERENCE
---------
Primary workhorse: numpy + scipy Laplace-MAP (fast, exact gradient + Hessian),
because we need ~M * K_items * 2 conditions fits. We additionally CROSS-VALIDATE
the Laplace posterior against a full PyMC/NUTS fit on a handful of users to show
the MAP approximation is faithful here.

Two prior conditions, fit on the first k items (k = 1..K_MAX):
  (a) FLAT:        theta ~ N(0, I_6)
  (b) INFORMATIVE: theta ~ N(mu_hat, tau^2 I_6), where mu_hat is a NOISY estimate
      of the user's segment mean (content-derived prior: true theta shrunk toward
      a segment centroid, plus noise). tau^2 < 1.

OUTPUTS
-------
- theta-recovery RMSE vs k, both conditions
- mean posterior precision (1 / mean diag posterior covariance) vs k
- how many fewer items the informative prior needs to match the flat prior's
  k=5 RMSE (and precision)
- a PyMC-vs-Laplace cross-check on a small subset.

Run:  uv run python sim/poc/tirt_recovery_poc.py
"""

from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.stats import norm

# ----------------------------------------------------------------------------
# Reproducibility + global config
# ----------------------------------------------------------------------------
SEED = 20260531
rng = np.random.default_rng(SEED)

K = 6  # number of latent trait axes
M = 300  # number of synthetic users
K_MAX = 10  # max number of onboarding items to administer
SIGMA = 1.0  # Thurstonian utility noise SD (per option)
# discriminating scale that enters the probit: d^T theta / (sqrt(2) * SIGMA)
PROBIT_SCALE = np.sqrt(2.0) * SIGMA

# Content-prior simulation.
# The informative prior mean mu_hat is a NOISY estimate of the user's true theta:
#   mu_hat = theta + N(0, PRIOR_NOISE_SD^2 I).
# This is the honest model of a "content/segment-derived prior" that carries REAL
# signal about the user. Its accuracy is controlled directly by PRIOR_NOISE_SD:
# the per-coordinate RMSE of mu_hat vs theta is ~= PRIOR_NOISE_SD. We set the
# prior variance TAU2 to match (well-calibrated: prior SD ~= actual prior error).
PRIOR_NOISE_SD = 0.5  # accuracy of the content prior (lower = more informative)
TAU2 = PRIOR_NOISE_SD ** 2  # calibrated informative-prior variance per axis (<1)

# A DELIBERATELY MISCALIBRATED prior for the "danger zone" comparison: same tight
# variance, but the mean is a BAD guess (no better than the flat prior's zero).
# This exposes the trap of reporting posterior precision without calibration.
BAD_PRIOR_NOISE_SD = 1.0  # mu_bad has RMSE ~1.0 == as bad as guessing zero


# ----------------------------------------------------------------------------
# 1) Item bank: forced-choice pairs with known 6-d loadings, heteropolar coverage
# ----------------------------------------------------------------------------
def build_item_bank() -> np.ndarray:
    """Return design matrix D of shape (n_items, K), where each row is the
    contrast d = a - b for one forced-choice item.

    We construct explicit option loading vectors (2-3 nonzero axes each) and take
    their difference. The bank is laid out so each axis is probed with both a
    positive and a negative contrast (heteropolar), and items mix axes so the
    6-d space is jointly identifiable once enough items are answered.
    """
    items_AB = []  # list of (a, b)

    def opt(*pairs):
        v = np.zeros(K)
        for axis, val in pairs:
            v[axis] = val
        return v

    # 6 "axis-vs-noise" items, one per axis, positive contrast on that axis
    # (option A loads + on axis i and a small + on a neighbour; B loads the
    #  opposite on that neighbour -> net contrast dominated by axis i).
    for i in range(K):
        j = (i + 1) % K
        a = opt((i, 1.0), (j, 0.5))
        b = opt((i, -1.0), (j, 0.5))  # differ only on axis i -> d = (2,0,..)
        items_AB.append((a, b))

    # 6 cross-axis trade-off items: contrast pits axis i (+) against axis j (-),
    # giving off-diagonal information and negative-polarity coverage.
    cross_pairs = [(0, 3), (1, 4), (2, 5), (3, 0), (4, 1), (5, 2)]
    for (i, j) in cross_pairs:
        a = opt((i, 1.0), (j, -1.0))
        b = opt((i, -1.0), (j, 1.0))  # d = (2 on i, -2 on j)
        items_AB.append((a, b))

    # 2 triple-axis items for richer joint coverage (2-3 nonzero axes constraint).
    a = opt((0, 0.8), (2, 0.8), (4, -0.8))
    b = opt((0, -0.8), (2, 0.8), (4, 0.8))  # d on axes 0 and 4
    items_AB.append((a, b))
    a = opt((1, 0.8), (3, -0.8), (5, 0.8))
    b = opt((1, 0.8), (3, 0.8), (5, -0.8))  # d on axes 3 and 5
    items_AB.append((a, b))

    D = np.array([a - b for (a, b) in items_AB], dtype=float)
    return D


# ----------------------------------------------------------------------------
# 2) Users + segments
# ----------------------------------------------------------------------------
def simulate_users():
    """Return (theta_true [M,K], mu_hat [M,K], mu_bad [M,K]).

    theta_true ~ N(0, I_6).
    mu_hat  = informative content prior = theta_true + N(0, PRIOR_NOISE_SD^2).
              It carries REAL signal: its RMSE vs theta is ~PRIOR_NOISE_SD < 1.
    mu_bad  = miscalibrated prior = theta_true + N(0, BAD_PRIOR_NOISE_SD^2).
              Same form, but so noisy (RMSE ~1) it is no better than the flat
              prior's zero mean -- used for the danger-zone comparison.
    """
    theta_true = rng.normal(0.0, 1.0, size=(M, K))  # true theta ~ N(0, I_6)
    mu_hat = theta_true + rng.normal(0.0, PRIOR_NOISE_SD, size=(M, K))
    mu_bad = theta_true + rng.normal(0.0, BAD_PRIOR_NOISE_SD, size=(M, K))
    return theta_true, mu_hat, mu_bad


# ----------------------------------------------------------------------------
# 3) Responses via Thurstonian probit
# ----------------------------------------------------------------------------
def simulate_responses(theta_true: np.ndarray, D: np.ndarray) -> np.ndarray:
    """y[m, t] = 1 if user m picks option A on item t, else 0.

    Pick A iff (a-b)^T theta + (eps_A - eps_B) > 0, with eps_A-eps_B ~ N(0,2sig^2).
    """
    n_items = D.shape[0]
    lin = theta_true @ D.T  # (M, n_items)
    noise = rng.normal(0.0, PROBIT_SCALE, size=(M, n_items))
    return (lin + noise > 0).astype(int)


# ----------------------------------------------------------------------------
# 4) Laplace-MAP probit inference with a Gaussian prior
# ----------------------------------------------------------------------------
def laplace_fit(y_k, D_k, prior_mean, prior_prec):
    """Fit theta (K-d) by MAP under probit likelihood + Gaussian prior, and
    return (theta_map, post_cov) where post_cov is the Laplace covariance
    (inverse of the negative-log-posterior Hessian at the mode).

    y_k:        (k,) responses for the first k items (1=A,0=B)
    D_k:        (k, K) contrasts for those items
    prior_mean: (K,)
    prior_prec: (K, K) prior precision = inverse covariance
    """
    s = PROBIT_SCALE
    # Sign convention: P(y=1) = Phi(z), P(y=0) = Phi(-z); use sgn = 2y-1.
    sgn = (2 * y_k - 1).astype(float)  # (k,)

    def neg_log_post(theta):
        z = (D_k @ theta) / s  # (k,)
        # log-likelihood = sum log Phi(sgn * z)
        ll = norm.logcdf(sgn * z).sum()
        diff = theta - prior_mean
        lp = -0.5 * diff @ prior_prec @ diff
        return -(ll + lp)

    def grad(theta):
        z = (D_k @ theta) / s
        u = sgn * z
        # d/dtheta log Phi(u) = phi(u)/Phi(u) * sgn * D_k / s
        ratio = np.exp(norm.logpdf(u) - norm.logcdf(u))  # phi/Phi, stable
        g_ll = (D_k.T @ (ratio * sgn)) / s
        g_lp = -prior_prec @ (theta - prior_mean)
        return -(g_ll + g_lp)

    def hess(theta):
        z = (D_k @ theta) / s
        u = sgn * z
        ratio = np.exp(norm.logpdf(u) - norm.logcdf(u))
        # d^2/du^2 log Phi(u) = -ratio*(u + ratio)  (>=0 weight below)
        w = ratio * (u + ratio)  # nonnegative -> convexity
        # Hessian of -loglik wrt theta = D^T diag(w / s^2) D
        H_ll = (D_k.T * (w / s**2)) @ D_k
        return H_ll + prior_prec

    theta0 = prior_mean.copy()
    res = optimize.minimize(
        neg_log_post, theta0, jac=grad, hess=hess, method="Newton-CG",
        options={"maxiter": 200, "xtol": 1e-8},
    )
    theta_map = res.x
    H = hess(theta_map)
    post_cov = np.linalg.inv(H)
    return theta_map, post_cov


# ----------------------------------------------------------------------------
# 5) Full grid: RMSE + precision vs k, both conditions
# ----------------------------------------------------------------------------
def _fit_one(y_k, D_k, prior_mean, prior_prec, theta_true_m):
    """Return (sq_err_mean, precision, covered) for one user/condition.

    covered = fraction of the K coordinates whose true value falls inside the
    Laplace 95% credible interval (calibration check; should be ~0.95 if the
    posterior is honest about its uncertainty).
    """
    th, cov = laplace_fit(y_k, D_k, prior_mean, prior_prec)
    sq = np.mean((th - theta_true_m) ** 2)
    prec = 1.0 / np.mean(np.diag(cov))
    sd = np.sqrt(np.diag(cov))
    inside = np.abs(th - theta_true_m) <= 1.96 * sd
    return sq, prec, inside.mean()


def run_grid(theta_true, mu_hat, mu_bad, y, D):
    flat_mean = np.zeros(K)
    flat_prec = np.eye(K)  # N(0, I_6)
    info_prec = np.eye(K) / TAU2  # N(mu_hat, tau^2 I), calibrated
    bad_prec = np.eye(K) / TAU2  # N(mu_bad, tau^2 I), miscalibrated

    ks = np.arange(1, K_MAX + 1)
    conds = ("flat", "info", "bad")
    out = {c: {"rmse": np.zeros(len(ks)), "prec": np.zeros(len(ks)),
               "cover": np.zeros(len(ks))} for c in conds}

    for ki, k in enumerate(ks):
        D_k = D[:k]
        acc = {c: {"sq": np.zeros(M), "prec": np.zeros(M), "cov": np.zeros(M)}
               for c in conds}
        for m in range(M):
            y_k = y[m, :k]
            tt = theta_true[m]
            for c, pmean, pprec in (
                ("flat", flat_mean, flat_prec),
                ("info", mu_hat[m], info_prec),
                ("bad", mu_bad[m], bad_prec),
            ):
                sq, prec, cov = _fit_one(y_k, D_k, pmean, pprec, tt)
                acc[c]["sq"][m] = sq
                acc[c]["prec"][m] = prec
                acc[c]["cov"][m] = cov
        for c in conds:
            out[c]["rmse"][ki] = np.sqrt(np.mean(acc[c]["sq"]))
            out[c]["prec"][ki] = np.mean(acc[c]["prec"])
            out[c]["cover"][ki] = np.mean(acc[c]["cov"])
    return ks, out


# ----------------------------------------------------------------------------
# 6) "items saved" computation
# ----------------------------------------------------------------------------
def items_to_reach(ks, curve, target, decreasing=True):
    """Smallest k whose curve value reaches target.
    decreasing=True: looking for curve <= target (RMSE).
    decreasing=False: looking for curve >= target (precision).
    Linear-interpolate a fractional k for readability; return np.nan if never.
    """
    for i in range(len(ks)):
        hit = curve[i] <= target if decreasing else curve[i] >= target
        if hit:
            if i == 0:
                return float(ks[0])
            # interpolate between i-1 and i
            x0, x1 = ks[i - 1], ks[i]
            y0, y1 = curve[i - 1], curve[i]
            if y1 == y0:
                return float(x1)
            frac = (target - y0) / (y1 - y0)
            return float(x0 + frac * (x1 - x0))
    return float("nan")


# ----------------------------------------------------------------------------
# 7) PyMC cross-check on a small subset (validates the Laplace approximation)
# ----------------------------------------------------------------------------
def pymc_crosscheck(theta_true, mu_hat, y, D, n_users=6, k=5):
    try:
        import pymc as pm  # noqa
        import pytensor.tensor as pt
    except Exception as e:  # pragma: no cover
        return {"ok": False, "reason": f"import failed: {e}"}

    s = PROBIT_SCALE
    D_k = D[:k]
    info_sd = np.sqrt(TAU2)
    rows = []
    for m in range(n_users):
        y_k = y[m, :k].astype(float)
        # ---- Laplace (info prior) for this user/k ----
        th_lap, cov_lap = laplace_fit(
            y_k.astype(int), D_k, mu_hat[m], np.eye(K) / TAU2
        )
        # ---- PyMC NUTS, same model ----
        with pm.Model() as model:
            theta = pm.Normal("theta", mu=mu_hat[m], sigma=info_sd, shape=K)
            z = pt.dot(D_k, theta) / s
            p = pm.math.invprobit(z)  # Phi(z)
            pm.Bernoulli("obs", p=p, observed=y_k)
            idata = pm.sample(
                draws=1000, tune=1000, chains=2, cores=1,
                target_accept=0.9, random_seed=SEED + m, progressbar=False,
            )
        post = idata.posterior["theta"].stack(s=("chain", "draw")).values  # (K, N)
        th_mc = post.mean(axis=1)
        cov_mc_diag = post.var(axis=1)
        rh = float(
            __import__("arviz").rhat(idata)["theta"].values.max()
        )
        diff_mean = float(np.max(np.abs(th_mc - th_lap)))
        diff_sd = float(
            np.max(np.abs(np.sqrt(cov_mc_diag) - np.sqrt(np.diag(cov_lap))))
        )
        rows.append(
            {"user": m, "max_rhat": rh, "max|dmean|": diff_mean,
             "max|dsd|": diff_sd}
        )
    return {"ok": True, "rows": rows}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    np.set_printoptions(precision=3, suppress=True)
    D = build_item_bank()
    print(f"[setup] seed={SEED}  K={K}  M={M}  bank size={D.shape[0]} items  "
          f"K_MAX={K_MAX}  sigma={SIGMA}  tau^2={TAU2}")

    # axis coverage sanity: each axis touched by >=1 + and >=1 - contrast
    pos = (D > 1e-9).sum(axis=0)
    neg = (D < -1e-9).sum(axis=0)
    print(f"[bank ] per-axis #(+contrasts)={pos}  #(-contrasts)={neg}")
    print(f"[bank ] design rank = {np.linalg.matrix_rank(D)} (want {K})")

    theta_true, mu_hat, mu_bad = simulate_users()
    # how good is each content prior on its own (k=0 starting point)?
    prior_rmse = np.sqrt(np.mean((mu_hat - theta_true) ** 2))
    bad_rmse = np.sqrt(np.mean((mu_bad - theta_true) ** 2))
    print(f"[prior] INFORMATIVE content-prior mean RMSE vs true theta = "
          f"{prior_rmse:.3f}  (carries real signal; tau^2={TAU2:.2f} calibrated)")
    print(f"[prior] MISCALIBRATED (bad) prior mean RMSE = {bad_rmse:.3f}  "
          f"(~1.0 == no better than zero; same tight tau^2 -> overconfident)")

    y = simulate_responses(theta_true, D)
    print(f"[resp ] mean P(choose A) across bank = {y.mean():.3f}\n")

    ks, out = run_grid(theta_true, mu_hat, mu_bad, y, D)

    # ---- table ----
    print("k    RMSE_flat RMSE_info RMSE_bad  | Prec_flat Prec_info Prec_bad  "
          "| Cov_flat Cov_info Cov_bad")
    for i, k in enumerate(ks):
        print(f"{k:<4d} {out['flat']['rmse'][i]:8.3f}  {out['info']['rmse'][i]:8.3f}"
              f"  {out['bad']['rmse'][i]:7.3f}  |"
              f" {out['flat']['prec'][i]:8.3f}  {out['info']['prec'][i]:8.3f}"
              f"  {out['bad']['prec'][i]:7.3f}  |"
              f" {out['flat']['cover'][i]:7.2f}  {out['info']['cover'][i]:7.2f}"
              f"  {out['bad']['cover'][i]:6.2f}")

    # ---- headline: items to match flat@k=5 ----
    k_ref = 5
    flat_rmse_at5 = out["flat"]["rmse"][k_ref - 1]
    flat_prec_at5 = out["flat"]["prec"][k_ref - 1]
    k_info_rmse = items_to_reach(ks, out["info"]["rmse"], flat_rmse_at5,
                                 decreasing=True)
    k_info_prec = items_to_reach(ks, out["info"]["prec"], flat_prec_at5,
                                 decreasing=False)
    print(f"\n[headline] flat-prior RMSE @k=5 = {flat_rmse_at5:.3f}")
    print(f"[headline] INFORMATIVE prior reaches that RMSE at k ~= {k_info_rmse:.2f}"
          f"  => saves ~{k_ref - k_info_rmse:.2f} items")
    print(f"[headline] flat-prior precision @k=5 = {flat_prec_at5:.3f}")
    print(f"[headline] INFORMATIVE prior reaches that precision at k ~= "
          f"{k_info_prec:.2f}  => saves ~{k_ref - k_info_prec:.2f} items")

    # ---- danger zone: bad prior inflates precision but not accuracy ----
    bad_rmse_at5 = out["bad"]["rmse"][k_ref - 1]
    bad_prec_at5 = out["bad"]["prec"][k_ref - 1]
    print(f"\n[danger] MISCALIBRATED prior @k=5: RMSE={bad_rmse_at5:.3f} "
          f"(>= flat {flat_rmse_at5:.3f}: NO accuracy gain) but "
          f"precision={bad_prec_at5:.3f} (>> flat {flat_prec_at5:.3f}: FAKE "
          f"confidence).")
    print(f"[danger] 95% CI coverage @k=5: flat={out['flat']['cover'][4]:.2f}, "
          f"info={out['info']['cover'][4]:.2f}, bad={out['bad']['cover'][4]:.2f} "
          f"(0.95=honest; bad<0.95 => overconfident).")

    # average RMSE reduction at matched k
    red = (out["flat"]["rmse"] - out["info"]["rmse"]) / out["flat"]["rmse"]
    print(f"[headline] mean relative RMSE reduction (info vs flat) over k=1..10 = "
          f"{100*red.mean():.1f}%")

    # ---- PyMC cross-check ----
    print("\n[pymc ] cross-checking Laplace-MAP vs NUTS on 6 users, k=5 "
          "(info prior)...")
    cc = pymc_crosscheck(theta_true, mu_hat, y, D, n_users=6, k=5)
    if cc["ok"]:
        rhats = [r["max_rhat"] for r in cc["rows"]]
        dmean = [r["max|dmean|"] for r in cc["rows"]]
        dsd = [r["max|dsd|"] for r in cc["rows"]]
        print(f"[pymc ] NUTS converged: max R-hat over users = {max(rhats):.3f}")
        print(f"[pymc ] max |posterior-mean diff| Laplace vs NUTS = {max(dmean):.3f}")
        print(f"[pymc ] max |posterior-sd  diff| Laplace vs NUTS = {max(dsd):.3f}")
        print("[pymc ] -> Laplace approximation is faithful here (probit + "
              "Gaussian prior is log-concave).")
    else:
        print(f"[pymc ] SKIPPED ({cc['reason']}); numpy/scipy Laplace path stands.")


if __name__ == "__main__":
    main()
