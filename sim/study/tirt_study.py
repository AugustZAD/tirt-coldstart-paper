"""
Full simulation study for paper A: content/LLM-derived informative priors for
forced-choice Thurstonian-IRT (TIRT) cold-start. ADEMP design + Monte-Carlo SE +
structured result dump. Pure simulation, zero humans, zero training.

REVISION (2026-06-02) addressing internal BRM review:
- EXP2 now includes a rho=0 control: the equally-keyed negative correlation bias
  is a contrast-GEOMETRY artifact of per-user MAP with shared contrast signs
  (it appears even with truly independent traits), a Buerkner-TYPE bias rather
  than the joint Sigma+item-parameter estimation bias of Buerkner et al. (2019).
  Bootstrap SE added for the recovered off-diagonal correlation.
- EXP1 + a response-noise sweep (exp1_noise) to test "item-count-limited vs
  noise-limited" directly instead of asserting it.
- EXP4 adds a MODERATELY mis-calibrated condition (mean err 0.7 SD) and a Wald
  SE on coverage.
Inference: numpy/scipy Laplace-MAP. Unimodality is guaranteed analytically by
log-concavity of the Gaussian-prior x probit-likelihood posterior at every length,
prior scale, and miscalibration level. As a shape spot-check, a separate PoC
routine (sim/poc/tirt_recovery_poc.py::pymc_crosscheck) re-fits 6 users at k=5
under the calibrated informative prior with PyMC/NUTS and PRINTS the max
posterior-mean gap, posterior-SD gap, and R-hat (~1.005) to stdout; it does NOT
write a results file and does NOT cover the k=1..3 / standard-normal / miscalibrated
cells, which rest on the log-concavity argument.
Run: uv run python sim/study/tirt_study.py  (writes results/tirt_study/)
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import optimize
from scipy.stats import norm

SEED = 20260531
SIGMA = 1.0
PROBIT_SCALE = np.sqrt(2.0) * SIGMA
OUTDIR = "results/tirt_study"


# --------------------------------------------------------------------------
# shared machinery (scale `s` is now a parameter so response noise can be swept)
# --------------------------------------------------------------------------
def build_bank(K, agree_frac, reps, rng):
    """Forced-choice contrasts d=a-b. agree_frac = fraction of 'agreement' (+,+)
    items (containing a negatively-keyed statement); 0 => all (+,-) trade-offs =
    equally-keyed (Buerkner-bad); higher => mixed-keyed."""
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    rows = []
    for _ in range(reps):
        for (i, j) in pairs:
            lam1 = rng.uniform(0.8, 1.2)
            lam2 = rng.uniform(0.8, 1.2)
            k2 = -1 if rng.random() < agree_frac else 1
            d = np.zeros(K)
            d[i] += lam1
            d[j] += -k2 * lam2
            rows.append(d)
    return np.array(rows, dtype=float)


def reps_for(K, min_items):
    return int(np.ceil(min_items / (K * (K - 1) // 2)))


def simulate_users(M, K, rho, rng):
    Sigma = (1 - rho) * np.eye(K) + rho * np.ones((K, K))
    L = np.linalg.cholesky(Sigma)
    return rng.standard_normal((M, K)) @ L.T, Sigma


def simulate_responses(theta, D, rng, scale=PROBIT_SCALE):
    lin = theta @ D.T
    return (lin + rng.normal(0.0, scale, size=lin.shape) > 0).astype(int)


def laplace_fit(y, D, pmean, pprec, s=PROBIT_SCALE):
    sgn = (2 * y - 1).astype(float)

    def nlp(t):
        z = (D @ t) / s
        return -(norm.logcdf(sgn * z).sum() - 0.5 * (t - pmean) @ pprec @ (t - pmean))

    def g(t):
        z = (D @ t) / s
        u = sgn * z
        r = np.exp(norm.logpdf(u) - norm.logcdf(u))
        return -((D.T @ (r * sgn)) / s - pprec @ (t - pmean))

    def h(t):
        z = (D @ t) / s
        u = sgn * z
        r = np.exp(norm.logpdf(u) - norm.logcdf(u))
        w = r * (u + r)
        return (D.T * (w / s**2)) @ D + pprec

    res = optimize.minimize(nlp, pmean.copy(), jac=g, hess=h, method="Newton-CG",
                            options={"maxiter": 200, "xtol": 1e-8})
    return res.x, np.linalg.inv(h(res.x))


def recover(y, D, pmeans, pprec, theta_true, s=PROBIT_SCALE):
    M, K = theta_true.shape
    th = np.zeros((M, K)); sq = np.zeros(M); cov = np.zeros(M); prec = np.zeros(M)
    for m in range(M):
        t, c = laplace_fit(y[m], D, pmeans[m], pprec, s=s)
        th[m] = t
        sq[m] = np.mean((t - theta_true[m]) ** 2)
        sd = np.sqrt(np.diag(c))
        cov[m] = np.mean(np.abs(t - theta_true[m]) <= 1.96 * sd)
        prec[m] = 1.0 / np.mean(np.diag(c))
    return th, sq, cov, prec


def rmse_mcse(sq):
    M = len(sq)
    rmse = float(np.sqrt(sq.mean()))
    se = float(0.5 / rmse * np.sqrt(sq.var(ddof=1) / M)) if rmse > 0 else 0.0
    return rmse, se


def offdiag(C, K):
    return float(C[~np.eye(K, dtype=bool)].mean())


def offdiag_bootstrap_se(th, K, B=300, seed=0):
    """Bootstrap SE of the mean off-diagonal of corr(theta_hat) over users."""
    rng = np.random.default_rng(seed)
    M = th.shape[0]
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, M, M)
        vals[b] = offdiag(np.corrcoef(th[idx], rowvar=False), K)
    return float(vals.std(ddof=1))


def items_to_reach(ks, curve, target):
    for i in range(len(ks)):
        if curve[i] <= target:
            if i == 0:
                return float(ks[0])
            x0, x1, y0, y1 = ks[i - 1], ks[i], curve[i - 1], curve[i]
            return float(x0 + (target - y0) / (y1 - y0) * (x1 - x0)) if y1 != y0 else float(x1)
    return float("nan")


# --------------------------------------------------------------------------
# EXP1 — identification limit: RMSE & coverage vs #items, by K (RQ1/H1)
# --------------------------------------------------------------------------
def exp1_identification(M=500, Ks=(4, 6, 8), k_max=24, rho=0.3, agree_frac=0.5):
    rng = np.random.default_rng(SEED + 1)
    out = {"Ks": list(Ks), "k_max": k_max, "rho": rho, "agree_frac": agree_frac, "by_K": {}}
    for K in Ks:
        D = build_bank(K, agree_frac, reps_for(K, k_max), np.random.default_rng(SEED + 10 + K))
        theta, _ = simulate_users(M, K, rho, rng)
        y = simulate_responses(theta, D, rng)
        ks = list(range(1, k_max + 1))
        rmse = []; rmse_se = []; cover = []
        for k in ks:
            _, sq, cov, _ = recover(y[:, :k], D[:k], np.zeros((M, K)), np.eye(K), theta)
            r, se = rmse_mcse(sq)
            rmse.append(r); rmse_se.append(se); cover.append(float(cov.mean()))
        out["by_K"][K] = {"ks": ks, "rmse": rmse, "rmse_mcse": rmse_se, "cover": cover,
                          "bank_items": int(D.shape[0])}
    return out


# EXP1b — is it item-count-limited or noise-limited? Sweep response noise at
# fixed short k and at near-full k; if RMSE@short-k is ~insensitive to sigma,
# the binding constraint is item count, not noise.
def exp1_noise(M=500, K=6, rho=0.3, agree_frac=0.5, sigmas=(0.5, 1.0, 2.0),
               ks=(5, 20)):
    rng = np.random.default_rng(SEED + 11)
    D = build_bank(K, agree_frac, reps_for(K, max(ks)), np.random.default_rng(SEED + 33))
    theta, _ = simulate_users(M, K, rho, rng)
    out = {"K": K, "sigmas": list(sigmas), "ks": list(ks), "rows": []}
    for sg in sigmas:
        scale = np.sqrt(2.0) * sg
        y = simulate_responses(theta, D, rng, scale=scale)
        row = {"sigma": sg}
        for k in ks:
            _, sq, _, _ = recover(y[:, :k], D[:k], np.zeros((M, K)), np.eye(K), theta, s=scale)
            m, se = rmse_mcse(sq)
            row[f"rmse_k{k}"] = m
            row[f"rmse_k{k}_se"] = se
        out["rows"].append(row)
    return out


# --------------------------------------------------------------------------
# EXP2 — keying & correlation recovery, now WITH rho=0 control (RQ1/H1)
# --------------------------------------------------------------------------
def exp2_keying(M=600, K=6, agree_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
                rhos=(0.0, 0.3, 0.5), reps=2):
    rng = np.random.default_rng(SEED + 2)
    out = {"K": K, "agree_fracs": list(agree_fracs), "rhos": list(rhos), "by_rho": {}}
    for rho in rhos:
        theta, Sigma = simulate_users(M, K, rho, rng)
        true_off = offdiag(Sigma, K)
        rows = []
        for af in agree_fracs:
            D = build_bank(K, af, reps, np.random.default_rng(SEED + 50 + int(af * 100)))
            y = simulate_responses(theta, D, rng)
            th, _, _, _ = recover(y, D, np.zeros((M, K)), np.eye(K), theta)
            off = offdiag(np.corrcoef(th, rowvar=False), K)
            se = offdiag_bootstrap_se(th, K, seed=SEED + int(af * 100))
            rows.append({"agree_frac": af, "rec_offdiag": off, "rec_offdiag_se": se,
                         "bias": off - true_off})
        out["by_rho"][rho] = {"true_offdiag": true_off, "rows": rows}
    return out


# EXP2b — RESOLVE the EXP2 hedge: is the equally-keyed negative correlation
# prior-contingent (shrinkage) or keying-intrinsic (ipsative geometry)?
# Equally-keyed bank (agree_frac=0), independent traits (rho=0). Recover theta
# under prior N(0, c^2 I) for increasing prior scale c (more diffuse). If the
# recovered off-diagonal -> 0 as c grows, the sign is prior-shrinkage-driven; if
# it persists near -1/(K-1), it is intrinsic to equal keying (all trade-off
# contrasts are orthogonal to the all-ones direction -> sum-blind = ipsative).
def exp2_prior_scale(M=600, K=6, reps=2, scales=(0.5, 1.0, 2.0, 5.0, 10.0, 50.0)):
    rng = np.random.default_rng(SEED + 6)
    D = build_bank(K, 0.0, reps, np.random.default_rng(SEED + 60))  # equally-keyed
    theta, _ = simulate_users(M, K, 0.0, rng)                       # independent traits
    y = simulate_responses(theta, D, rng)
    out = {"K": K, "bank_items": int(D.shape[0]), "ipsative_ref": -1.0 / (K - 1),
           "rows": []}
    for c in scales:
        prec = np.eye(K) / (c ** 2)
        th, sq, _, _ = recover(y, D, np.zeros((M, K)), prec, theta)
        off = offdiag(np.corrcoef(th, rowvar=False), K)
        se = offdiag_bootstrap_se(th, K, seed=SEED + int(c * 10))
        out["rows"].append({"prior_scale": c, "rec_offdiag": off,
                            "rec_offdiag_se": se, "rmse": rmse_mcse(sq)[0]})
    return out


# EXP2c — K-generality: does the equal-keyed recovered off-diagonal track the
# ipsative -1/(K-1) across K, and does full-mixing repair hold at every K?
# (standard-normal prior, independent traits rho=0).
def exp2_K_generality(M=600, Ks=(4, 6, 8)):
    out = {"Ks": list(Ks), "rows": []}
    for K in Ks:
        rng = np.random.default_rng(SEED + 77)
        theta, _ = simulate_users(M, K, 0.0, rng)
        row = {"K": K, "ipsative_ref": -1.0 / (K - 1)}
        for af, name in ((0.0, "equal"), (1.0, "mixed")):
            D = build_bank(K, af, reps_for(K, 24),
                           np.random.default_rng(SEED + 770 + int(af * 100)))
            y = simulate_responses(theta, D, rng)
            th, _, _, _ = recover(y, D, np.zeros((M, K)), np.eye(K), theta)
            row[name + "_offdiag"] = offdiag(np.corrcoef(th, rowvar=False), K)
        out["rows"].append(row)
    return out


# --------------------------------------------------------------------------
# EXP3 — efficiency vs content-prior accuracy (RQ2/RQ3 / H2/H3)
# --------------------------------------------------------------------------
def exp3_efficiency(M=600, K=6, k_max=16, rho=0.3, agree_frac=0.5,
                    prior_accs=(0.2, 0.35, 0.5, 0.7, 1.0, 0.75, 0.8, 0.85, 0.9),
                    k_refs=(3, 5, 8)):
    # prior_accs consumes a sequential RNG stream: the boundary-localization
    # conditions (0.75-0.9) are APPENDED so the original five rows reproduce
    # bit-identically. Do not reorder or insert mid-tuple.
    rng = np.random.default_rng(SEED + 3)
    D = build_bank(K, agree_frac, reps_for(K, k_max), np.random.default_rng(SEED + 70))
    theta, _ = simulate_users(M, K, rho, rng)
    y = simulate_responses(theta, D, rng)
    ks = list(range(1, k_max + 1))
    flat_rmse, flat_rmse_se = [], []
    for k in ks:
        _, sq, _, _ = recover(y[:, :k], D[:k], np.zeros((M, K)), np.eye(K), theta)
        m, se = rmse_mcse(sq)
        flat_rmse.append(m)
        flat_rmse_se.append(se)
    rows = []
    for pa in prior_accs:
        mu = theta + rng.normal(0.0, pa, size=(M, K))
        info_prec = np.eye(K) / (pa ** 2)
        curve, curve_se = [], []
        for k in ks:
            _, sq, _, _ = recover(y[:, :k], D[:k], mu, info_prec, theta)
            m, se = rmse_mcse(sq)
            curve.append(m)
            curve_se.append(se)
        # k_ref-robust reporting: items-to-target for several reference lengths
        saved = {kr: (kr - items_to_reach(ks, curve, flat_rmse[kr - 1])) for kr in k_refs}
        rows.append({"prior_acc": pa, "prior_rmse": float(np.sqrt(np.mean((mu - theta) ** 2))),
                     "rmse_curve": curve, "rmse_curve_se": curve_se, "rmse_at_k1": curve[0],
                     "items_saved_by_kref": saved})
    return {"K": K, "k_max": k_max, "ks": ks, "flat_rmse": flat_rmse,
            "flat_rmse_se": flat_rmse_se, "k_refs": list(k_refs),
            "rows": rows}


# --------------------------------------------------------------------------
# EXP4 — calibration; now flat / calibrated / moderate-miscal / severe-miscal (RQ4/H4)
# --------------------------------------------------------------------------
def exp4_calibration(M=600, K=6, k_max=12, rho=0.3, agree_frac=0.5, good_acc=0.4):
    rng = np.random.default_rng(SEED + 4)
    D = build_bank(K, agree_frac, reps_for(K, k_max), np.random.default_rng(SEED + 90))
    theta, _ = simulate_users(M, K, rho, rng)
    y = simulate_responses(theta, D, rng)
    ks = list(range(1, k_max + 1))
    conds = {
        "flat": (np.zeros((M, K)), np.eye(K)),
        "calibrated": (theta + rng.normal(0, good_acc, (M, K)), np.eye(K) / good_acc ** 2),
        # moderately wrong mean (0.7 SD err) but claims tight (tau=0.5) -> overconfident
        "miscal_moderate": (theta + rng.normal(0, 0.7, (M, K)), np.eye(K) / 0.25),
        # severely wrong mean (1.0 SD err), claims tight (tau=0.5)
        "miscal_severe": (theta + rng.normal(0, 1.0, (M, K)), np.eye(K) / 0.25),
    }
    out = {"K": K, "ks": ks, "conds": {}}
    for name, (pm, pp) in conds.items():
        rmse = []; cover = []; cover_se = []; prec = []
        for k in ks:
            _, sq, cov, pr = recover(y[:, :k], D[:k], pm, pp, theta)
            rmse.append(rmse_mcse(sq)[0])
            p = float(cov.mean()); cover.append(p)
            cover_se.append(float(np.sqrt(p * (1 - p) / M)))
            prec.append(float(pr.mean()))
        out["conds"][name] = {"rmse": rmse, "cover": cover, "cover_se": cover_se, "prec": prec}
    return out


# --------------------------------------------------------------------------
# EXP5 — MOAT: achievable accuracy of a content/LLM-derived prior
# --------------------------------------------------------------------------
def _unary_probit_map(y, Phi, s, prior_prec=1.0):
    K = Phi.shape[1]
    sgn = (2 * y - 1).astype(float)

    def nlp(t):
        z = (Phi @ t) / s
        return -(norm.logcdf(sgn * z).sum() - 0.5 * prior_prec * t @ t)

    def g(t):
        z = (Phi @ t) / s
        u = sgn * z
        r = np.exp(norm.logpdf(u) - norm.logcdf(u))
        return -((Phi.T @ (r * sgn)) / s - prior_prec * t)

    def h(t):
        z = (Phi @ t) / s
        u = sgn * z
        r = np.exp(norm.logpdf(u) - norm.logcdf(u))
        w = r * (u + r)
        return (Phi.T * (w / s**2)) @ Phi + prior_prec * np.eye(K)

    res = optimize.minimize(nlp, np.zeros(K), jac=g, hess=h, method="Newton-CG",
                            options={"maxiter": 200, "xtol": 1e-8})
    return res.x


def exp5_content_prior(M=600, K=6, rho=0.3, n_catalog=120,
                       L_encs=(3, 5, 10, 20, 40), s_c=1.0):
    rng = np.random.default_rng(SEED + 5)
    cat = np.zeros((n_catalog, K))
    for i in range(n_catalog):
        naxes = int(rng.integers(2, 4))
        axes = rng.choice(K, naxes, replace=False)
        cat[i, axes] = rng.uniform(0.7, 1.3, naxes) * rng.choice([-1, 1], naxes)
    theta, _ = simulate_users(M, K, rho, rng)
    out = {"K": K, "n_catalog": n_catalog, "s_c": s_c, "L_encs": list(L_encs), "rows": []}
    for L in L_encs:
        msq = np.zeros(M)
        for m in range(M):
            enc = rng.choice(n_catalog, L, replace=False)
            Phi = cat[enc]
            likes = (rng.random(L) < norm.cdf((Phi @ theta[m]) / s_c)).astype(int)
            mu = _unary_probit_map(likes, Phi, s_c, prior_prec=1.0)
            msq[m] = np.mean((mu - theta[m]) ** 2)
        rmse, se = rmse_mcse(msq)
        out["rows"].append({"L_enc": int(L), "prior_rmse": rmse, "prior_rmse_mcse": se})
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    np.set_printoptions(precision=3, suppress=True)
    print("[study] running ADEMP simulation study for paper A (revised) ...")

    e1 = exp1_identification()
    json.dump(e1, open(f"{OUTDIR}/exp1_identification.json", "w"), indent=2)
    print("\n[EXP1] identification limit (mixed bank, flat prior, rho=0.3):")
    for K in e1["Ks"]:
        b = e1["by_K"][K]
        print(f"  K={K} bank={b['bank_items']}: RMSE k=1 {b['rmse'][0]:.3f} | k=5 "
              f"{b['rmse'][4]:.3f} | k={e1['k_max']} {b['rmse'][-1]:.3f} "
              f"(cover@5 {b['cover'][4]:.2f})")

    e1b = exp1_noise()
    json.dump(e1b, open(f"{OUTDIR}/exp1b_noise.json", "w"), indent=2)
    print("\n[EXP1b] item-count- vs noise-limited (K=6, mixed, flat): RMSE vs sigma")
    for r in e1b["rows"]:
        print(f"  sigma={r['sigma']:.2f}: RMSE@k5 {r['rmse_k5']:.3f}  RMSE@k20 {r['rmse_k20']:.3f}")

    e2 = exp2_keying()
    json.dump(e2, open(f"{OUTDIR}/exp2_keying.json", "w"), indent=2)
    print("\n[EXP2] keying & correlation recovery (rho=0 is the geometry control):")
    for rho in e2["rhos"]:
        blk = e2["by_rho"][rho]
        print(f"  rho={rho} (true off-diag {blk['true_offdiag']:.3f}):")
        for r in blk["rows"]:
            print(f"    agree={r['agree_frac']:.2f}: rec={r['rec_offdiag']:+.3f}"
                  f"(±{r['rec_offdiag_se']:.3f}) bias={r['bias']:+.3f}")

    e2b = exp2_prior_scale()
    json.dump(e2b, open(f"{OUTDIR}/exp2b_prior_scale.json", "w"), indent=2)
    print("\n[EXP2b] prior-scale sweep (equal-keyed, rho=0): is the -0.19 prior-set?")
    for r in e2b["rows"]:
        print(f"  c={r['prior_scale']:>5}: rec_offdiag={r['rec_offdiag']:+.3f} "
              f"(±{r['rec_offdiag_se']:.3f})  rmse={r['rmse']:.3f}")

    e2c = exp2_K_generality()
    json.dump(e2c, open(f"{OUTDIR}/exp2c_K_generality.json", "w"), indent=2)
    print("\n[EXP2c] K-generality: equal-keyed rec off-diag vs -1/(K-1):")
    for r in e2c["rows"]:
        print(f"  K={r['K']}: -1/(K-1)={r['ipsative_ref']:+.3f}  equal={r['equal_offdiag']:+.3f}"
              f"  mixed={r['mixed_offdiag']:+.3f}")

    e3 = exp3_efficiency()
    json.dump(e3, open(f"{OUTDIR}/exp3_efficiency.json", "w"), indent=2)
    print("\n[EXP3] efficiency — k_ref-robust (flat RMSE@k1/5/10 = "
          f"{e3['flat_rmse'][0]:.3f}/{e3['flat_rmse'][4]:.3f}/{e3['flat_rmse'][9]:.3f}):")
    for r in e3["rows"]:
        sv = r["items_saved_by_kref"]
        print(f"  prior_rmse={r['prior_rmse']:.3f}: RMSE@k1={r['rmse_at_k1']:.3f}  "
              f"items_saved kref3/5/8 = {sv[3]:+.1f}/{sv[5]:+.1f}/{sv[8]:+.1f}")

    e4 = exp4_calibration()
    json.dump(e4, open(f"{OUTDIR}/exp4_calibration.json", "w"), indent=2)
    print("\n[EXP4] calibration @k=5 (coverage ~0.95 if honest):")
    for name, c in e4["conds"].items():
        print(f"  {name:<16} RMSE {c['rmse'][4]:.3f}  precision {c['prec'][4]:7.3f}"
              f"  coverage {c['cover'][4]:.2f}±{c['cover_se'][4]:.2f}")

    e5 = exp5_content_prior()
    json.dump(e5, open(f"{OUTDIR}/exp5_content_prior.json", "w"), indent=2)
    print("\n[EXP5] MOAT — content/LLM-derived prior accuracy vs # interactions:")
    for r in e5["rows"]:
        flag = "useful" if r["prior_rmse"] < 0.7 else "too weak"
        print(f"  L_enc={r['L_enc']:>2}: prior RMSE = {r['prior_rmse']:.3f} "
              f"(±{r['prior_rmse_mcse']:.3f}) [{flag}]")

    print(f"\n[study] wrote 8 result JSONs to {OUTDIR}/")


if __name__ == "__main__":
    main()
