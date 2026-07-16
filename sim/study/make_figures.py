"""Generate the main figures for paper A from results/tirt_study/*.json.
Run: uv run python sim/study/make_figures.py  -> figures/A/*.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = "results/tirt_study"
OUT = "figures/A"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3})


def load(name):
    return json.load(open(f"{RES}/{name}.json"))


# Fig 1 — identification limit: RMSE vs #items, by K
def fig1():
    e = load("exp1_identification")
    markers = {4: "o", 6: "s", 8: "^"}
    plt.figure(figsize=(5, 3.6))
    for i, K in enumerate(e["Ks"]):
        b = e["by_K"][str(K)] if str(K) in e["by_K"] else e["by_K"][K]
        m = markers.get(K, ["o", "s", "^", "D", "v"][i % 5])
        plt.errorbar(b["ks"], b["rmse"], yerr=b["rmse_mcse"], marker=m, ms=4,
                     capsize=2, label=f"K={K}")
    plt.xlabel("# forced-choice onboarding items (k)")
    plt.ylabel(r"$\theta$-recovery RMSE")
    plt.title("Identification limit:\nshort FC onboarding is item-count-limited", fontsize=10)
    plt.legend(title="latent traits")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1_identification.png"); plt.savefig(f"{OUT}/fig1_identification.pdf"); plt.close()


# Fig 2 — keying catastrophe -> escape (headline)
def fig2():
    e = load("exp2_keying")
    markers = {0.0: "o", 0.3: "s", 0.5: "^"}
    plt.figure(figsize=(5, 3.6))
    for i, rho in enumerate(e["rhos"]):
        blk = e["by_rho"][str(rho)] if str(rho) in e["by_rho"] else e["by_rho"][rho]
        xs = [r["agree_frac"] for r in blk["rows"]]
        ys = [r["bias"] for r in blk["rows"]]
        yerr = [r.get("rec_offdiag_se", 0.0) for r in blk["rows"]]
        m = markers.get(rho, ["o", "s", "^", "D", "v"][i % 5])
        plt.errorbar(xs, ys, yerr=yerr, marker=m, capsize=2, label=fr"true $\rho$={rho}")
    plt.axhline(0, color="k", lw=0.8, ls="--")
    plt.xlabel("fraction of mixed-keyed (agreement) items")
    plt.ylabel("bias in recovered trait correlation")
    plt.title("Mixed keying removes a contrast-geometry\ncorrelation artifact", fontsize=10)
    plt.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2_keying.png"); plt.savefig(f"{OUT}/fig2_keying.pdf"); plt.close()


# Fig 2b — prior-scale sweep: the equally-keyed correlation is prior-set, not the truth
def fig2b():
    e = load("exp2b_prior_scale")
    xs = [r["prior_scale"] for r in e["rows"]]
    off = [r["rec_offdiag"] for r in e["rows"]]
    off_se = ([r["rec_offdiag_se"] for r in e["rows"]]
              if all("rec_offdiag_se" in r for r in e["rows"]) else None)
    rmse = [r["rmse"] for r in e["rows"]]
    fig, ax1 = plt.subplots(figsize=(5, 3.6))
    ax1.set_xscale("log")
    ax1.axhline(0, color="k", lw=0.6, ls="--")
    ax1.axhline(e["ipsative_ref"], color="grey", lw=0.8, ls=":",
                label=r"$-1/(K-1)$")
    if off_se is not None:
        ax1.errorbar(xs, off, yerr=off_se, marker="o", color="C0", capsize=2,
                      label="recovered off-diag corr")
    else:
        ax1.plot(xs, off, marker="o", color="C0", label="recovered off-diag corr")
    ax1.set_xlabel(r"prior scale $c$  (prior $\mathcal{N}(0,c^2 I)$)")
    ax1.set_ylabel("recovered trait correlation", color="C0")
    ax2 = ax1.twinx()
    ax2.plot(xs, rmse, marker="s", color="C3", label=r"$\theta$-RMSE")
    ax2.set_ylabel(r"$\theta$-recovery RMSE", color="C3")
    ax1.set_title("Equally-keyed correlation is prior-set,\nnot the truth ($\\rho=0$)", fontsize=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2b_prior_scale.png"); plt.savefig(f"{OUT}/fig2b_prior_scale.pdf"); plt.close()


# Fig 3 — efficiency: (a) RMSE vs k for flat vs informative priors of varied
# accuracy; (b) onboarding items saved vs realized prior error, by k_ref budget
def fig3():
    e = load("exp3_efficiency")
    ks = e["ks"]
    original_accs = set(list(dict.fromkeys(r["prior_acc"] for r in e["rows"]))[:5])  # first five rows = original grid
    rows_a = [r for r in e["rows"] if r["prior_acc"] in original_accs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    # (a) RMSE vs k: standard-normal baseline + the five original informative priors
    ax1.errorbar(ks, e["flat_rmse"], yerr=e.get("flat_rmse_se"), marker="s", color="k",
                 capsize=2, label="standard-normal baseline")
    for r in rows_a:
        ax1.errorbar(ks, r["rmse_curve"], yerr=r.get("rmse_curve_se"), marker=".", ms=4,
                     capsize=2, label=f"info prior err={r['prior_rmse']:.2f}")
    ax1.axhline(e["flat_rmse"][4], color="grey", lw=0.8, ls=":",
                label="standard-normal baseline @ k=5")
    ax1.set_xlabel("# forced-choice onboarding items (k)")
    ax1.set_ylabel(r"$\theta$-recovery RMSE")
    ax1.set_title("(a)", fontsize=10)
    # Curves span nearly the full vertical range across all k, so any in-axes
    # corner collides with a line; place the legend in the margin below instead.
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7)

    # (b) items saved vs realized prior error, for each k_ref onboarding budget
    rows_b = sorted(e["rows"], key=lambda r: r["prior_rmse"])
    xs_b = [r["prior_rmse"] for r in rows_b]
    markers = {3: "o", 5: "s", 8: "^"}
    for k_ref in e["k_refs"]:
        ys_b = [r["items_saved_by_kref"].get(str(k_ref), r["items_saved_by_kref"].get(k_ref))
                for r in rows_b]
        ax2.plot(xs_b, ys_b, marker=markers.get(k_ref, "o"), ls="-",
                 label=f"k_ref = {k_ref} items")
    ax2.axhline(0, color="grey", lw=0.8, ls="--")
    ax2.set_xlabel("realized prior error (trait SD)")
    ax2.set_ylabel("onboarding items saved")
    ax2.set_title("(b)", fontsize=10)
    ax2.legend(fontsize=8)

    fig.suptitle("Content-derived priors buy measurement efficiency", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    # bbox_inches="tight" so the below-axes legend on panel (a) isn't clipped.
    plt.savefig(f"{OUT}/fig3_efficiency.png", bbox_inches="tight")
    plt.savefig(f"{OUT}/fig3_efficiency.pdf", bbox_inches="tight")
    plt.close()


# Fig 4 — calibration: coverage vs k, three conditions
def fig4():
    e = load("exp4_calibration")
    ks = e["ks"]
    label_map = {"flat": "standard-normal baseline", "calibrated": "calibrated",
                 "miscal_moderate": "moderately miscalibrated",
                 "miscal_severe": "severely miscalibrated"}
    plt.figure(figsize=(5, 4.3))
    for name, c in e["conds"].items():
        plt.plot(ks, c["cover"], marker="o", ms=3, label=label_map.get(name, name))
    plt.axhline(0.95, color="k", lw=0.8, ls="--")
    plt.ylim(0.5, 1.0)
    plt.xlabel("# forced-choice onboarding items (k)")
    plt.ylabel("95% credible-interval coverage")
    plt.title("Coverage catches a mis-calibrated prior\n(precision does not)", fontsize=10)
    # The four series span nearly the whole 0.5-1.0 range, so an in-axes legend
    # collides with a curve regardless of corner; place it in the margin below.
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig4_calibration.png", bbox_inches="tight")
    plt.savefig(f"{OUT}/fig4_calibration.pdf", bbox_inches="tight")
    plt.close()


# Fig 5 — moat: content-prior accuracy vs # initial content interactions
def fig5():
    e = load("exp5_content_prior")
    xs = [r["L_enc"] for r in e["rows"]]
    ys = [r["prior_rmse"] for r in e["rows"]]
    es = [r["prior_rmse_mcse"] for r in e["rows"]]
    plt.figure(figsize=(5, 3.6))
    plt.axhspan(0.7, 0.8, color="gray", alpha=0.25, zorder=0,
                label="useful band (Sec. 5.3)")
    plt.errorbar(xs, ys, yerr=es, marker="o", capsize=2, zorder=3)
    plt.xlabel("# initial content interactions (L)")
    plt.ylabel(r"content-derived prior RMSE vs true $\theta$")
    plt.title("Content prior reaches the 0.7–0.8-SD\nuseful band by L≈7–13", fontsize=10)
    plt.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/fig5_content_prior.png"); plt.savefig(f"{OUT}/fig5_content_prior.pdf"); plt.close()


if __name__ == "__main__":
    for f in (fig1, fig2, fig2b, fig3, fig4, fig5):
        try:
            f(); print(f"[fig] {f.__name__} ok")
        except Exception as e:  # noqa
            print(f"[fig] {f.__name__} FAILED: {e}")
    print(f"[fig] wrote PNGs to {OUT}/")
