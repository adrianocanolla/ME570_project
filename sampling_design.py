"""Experiment 1: where to place surveillance hits, and how much to trust the reconstruction.

Each hit gives x, y, z at one time with N(0, SIGMA_N^2) noise. Estimator: MAP with the
data-driven prior. Placements:
  periodic      fixed update interval, random phase per encounter (operational reference)
  random        random times per encounter
  QR, D-optimal, max-sigma (HW3 rule), CPA-weighted (weighted A-optimal on the horizontal
  position around the time of closest approach)
Baselines: random hits + least squares (course baseline), periodic hits + constant velocity.
Also: uncertainty maps vs actual error, Monte Carlo check of the sigma map, calibration of
posterior intervals on the horizontal miss distance (HMD), noise and rank checks.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gappy as gp

KS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
K_UQ = 6                      # hits used for the uncertainty figure and paired tests
K_CAL = [3, 6, 10]
K_RANK = [3, 6, 12]
R_CHECK = 30
LEVELS = [0.5, 0.8, 0.9, 0.95]
NOISE_LEVELS = [30.0, 100.0, 300.0]
CLOSE_FT = 4000.0             # "close" encounters: true HMD below DO-365 DMOD

X, t, test, meta = gp.load()
Xtr, Xte = X[:, ~test], X[:, test]
N = Xte.shape[1]
hmd_te = gp.hmd(Xte)
close = hmd_te < CLOSE_FT
r = gp.choose_rank(Xtr)
w_cpa = gp.cpa_weights(Xtr)
E = np.random.default_rng(gp.SEED).standard_normal(Xte.shape)     # same noise for every method

DESIGNS = {"QR": lambda m, k: gp.place_qr(m, k),
           "D-optimal": lambda m, k: gp.place_dopt(m, k),
           "max-sigma": lambda m, k: gp.place_maxsigma(m, k),
           "CPA-weighted": lambda m, k: gp.place_weighted_aopt(m, k, w_cpa)}
DRAWN = {"periodic": gp.place_periodic, "random": gp.place_random}
CASES = [("periodic", "MAP"), ("random", "MAP")] + [(d, "MAP") for d in DESIGNS] + \
        [("random", "LS"), ("periodic", "CV")]
LABEL = {"LS": "least squares", "CV": "constant velocity", "MAP": "MAP"}


def hit_sets(model, place, k, rng):
    """Hit times for each test encounter."""
    if place in DRAWN:
        return [np.sort(DRAWN[place](k, rng)) for _ in range(N)]
    return [np.sort(DESIGNS[place](model, k))] * N


def run(model, Y, place, est, k, rng):
    Xh = gp.reconstruct(model, hit_sets(model, place, k, rng), Y, t, est)
    e_x, e_h = gp.rmse(Xte, Xh), np.abs(gp.hmd(Xh) - hmd_te)
    row = dict(placement=place, estimator=est, k=k, rmse_ft=np.median(e_x),
               hmd_err_ft=np.median(e_h), hmd_err_close_ft=np.median(e_h[close]))
    return row, e_x, e_h


def paired(e_a, e_b, rng, n_boot=2000):
    """Fraction of encounters where a beats b, and 95% bootstrap CI of median(e_b - e_a)."""
    d = e_b - e_a
    boot = [np.median(rng.choice(d, len(d))) for _ in range(n_boot)]
    return dict(frac_a_better=float(np.mean(d > 0)), median_diff_ft=float(np.median(d)),
                ci95_ft=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def main():
    os.makedirs(gp.FIG, exist_ok=True)
    os.makedirs(gp.RES, exist_ok=True)
    rng = np.random.default_rng(gp.SEED)
    model = gp.fit_pod(Xtr, r)
    Y = Xte + gp.SIGMA_N * E
    summary = {"r": r, "eta_ft": model["eta"], "sigma_n_ft": gp.SIGMA_N, "n_test": N, "n_close": int(close.sum())}

    # 1. placement comparison over k
    rows, per_enc = [], {}
    for k in KS:
        for p, est in CASES:
            row, e_x, e_h = run(model, Y, p, est, k, rng)
            rows.append(row)
            if k == K_UQ:
                per_enc[(p, est)] = (e_x, e_h)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(gp.RES, "sampling_design.csv"), index=False, float_format="%.1f")
    for col in ["rmse_ft", "hmd_err_ft"]:
        print(col)
        print(df.pivot_table(index="k", columns=["placement", "estimator"], values=col).round(0).to_string())

    comparisons = [("D-optimal", "MAP", "periodic", "MAP"), ("CPA-weighted", "MAP", "periodic", "MAP"),
                   ("CPA-weighted", "MAP", "D-optimal", "MAP"), ("periodic", "MAP", "periodic", "CV"),
                   ("periodic", "MAP", "random", "LS")]
    summary[f"paired_k{K_UQ}"] = {
        f"{a} {ea} vs {b} {eb}": {"rmse": paired(per_enc[(a, ea)][0], per_enc[(b, eb)][0], rng),
                                  "hmd": paired(per_enc[(a, ea)][1], per_enc[(b, eb)][1], rng)}
        for a, ea, b, eb in comparisons}

    # 2. noise sensitivity (r fixed) and rank check
    sens = []
    for sn in NOISE_LEVELS:
        m_sn = gp.fit_pod(Xtr, r, sigma_n=sn)
        for p, est in CASES:
            sens.append(dict(sigma_n_ft=sn, **run(m_sn, Xte + sn * E, p, est, K_UQ, rng)[0]))
    pd.DataFrame(sens).to_csv(os.path.join(gp.RES, "noise_sensitivity.csv"), index=False, float_format="%.1f")

    rank = []
    for rr in [r, R_CHECK]:
        m_r = gp.fit_pod(Xtr, rr)
        for k in K_RANK:
            for p in ["periodic", "D-optimal", "CPA-weighted"]:
                rank.append(dict(r=rr, eta_ft=m_r["eta"], **run(m_r, Y, p, "MAP", k, rng)[0]))
    rank = pd.DataFrame(rank)
    rank.to_csv(os.path.join(gp.RES, "rank_check.csv"), index=False, float_format="%.1f")
    print(rank.to_string(index=False))

    # 3. uncertainty: sigma maps vs actual error (D-optimal, K_UQ hits)
    times = np.sort(gp.place_dopt(model, K_UQ))
    rows_h = gp.hit_rows(times)
    Xh = gp.map_estimate(model, rows_h, Y)
    emp = np.sqrt(gp.per_time(np.mean((Xh - Xte) ** 2, axis=1)))
    maps = {"noise only (lecture map)": gp.noise_sigma(model, rows_h),
            "posterior, r modes": gp.posterior_sigma(model, rows_h, trunc=False),
            "posterior + dropped modes": gp.posterior_sigma(model, rows_h)}
    maps = {k: np.sqrt(gp.per_time(v ** 2)) for k, v in maps.items()}
    summary["sigma_map_over_actual_error"] = {k: float(np.mean(v / emp)) for k, v in maps.items()}

    # Monte Carlo check of the lecture map (HW3 3c): one encounter, 200 noise draws of std eta
    x0 = Xte[:, [0]]
    Ymc = x0 + model["eta"] * rng.standard_normal((len(x0), 200))
    sd_mc = gp.map_estimate(model, rows_h, Ymc).std(axis=1, ddof=1)
    sd_an = gp.noise_sigma(model, rows_h)
    summary["monte_carlo_check"] = {"mean_ratio": float(np.mean(sd_mc / sd_an)),
                                    "corr": float(np.corrcoef(sd_mc, sd_an)[0, 1])}

    # calibration of posterior HMD intervals
    cal = []
    for place in ["periodic", "D-optimal", "CPA-weighted"]:
        for k in K_CAL:
            sets = hit_sets(model, place, k, rng)
            Xk = gp.reconstruct(model, sets, Y, t)
            for trunc in [False, True]:
                samples = gp.hmd_samples_sets(model, sets, Xk, rng, trunc=trunc)
                for q, (c, w) in gp.coverage(samples, hmd_te, LEVELS).items():
                    cal.append(dict(placement=place, k=k, dropped_modes=trunc, level=q,
                                    coverage=c, median_width_ft=w))
    cal = pd.DataFrame(cal)
    cal.to_csv(os.path.join(gp.RES, "calibration.csv"), index=False, float_format="%.3f")
    print(cal[cal.level == 0.9].to_string(index=False))

    json.dump(summary, open(os.path.join(gp.RES, "sampling_design.json"), "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))

    # ---------------------------------------------------------------- figures
    color = {"periodic": "C0", "random": "C7", "QR": "C2", "D-optimal": "C3", "max-sigma": "C4", "CPA-weighted": "C1"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for j, col in enumerate(["rmse_ft", "hmd_err_ft"]):
        for p, est in CASES:
            d = df[(df.placement == p) & (df.estimator == est)]
            if est == "MAP":
                ax[j].semilogy(d.k, d[col], "o-", ms=4, color=color[p], label=p)
            else:
                ax[j].semilogy(d.k, d[col], "k--" if est == "LS" else "k:", label=f"{p}, {LABEL[est]}")
        ax[j].set(xlabel="number of hits k", xticks=[2, 4, 6, 8, 10, 12, 15, 20])
    ax[0].set(ylabel="median RMSE (ft)", title="Trajectory")
    ax[1].set(ylabel="median |HMD error| (ft)", title="Horizontal miss distance")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(gp.FIG, "fig2_sampling_design.png"), dpi=200)

    fig, ax = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
    names = ["periodic"] + list(DESIGNS)
    for j, k in enumerate([K_UQ, 12]):
        for i, p in enumerate(names):
            tk = hit_sets(model, p, k, rng)[0]
            ax[j].plot(t[tk], np.full(len(tk), i), "|", ms=14, mew=2, color=color[p])
        ax[j].set(yticks=range(len(names)), yticklabels=names, xlabel="t - tCPA (s)",
                  title=f"k = {k} hits", xlim=(-62, 62), ylim=(-0.6, len(names) - 0.4))
    fig.tight_layout()
    fig.savefig(os.path.join(gp.FIG, "fig3_hit_times.png"), dpi=200)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for (name, v), c in zip(maps.items(), ["C4", "C0", "C3"]):
        ax[0].semilogy(t, v, color=c, label=name)
    ax[0].semilogy(t, emp, "k--", label="actual RMS error (test)")
    ax[0].plot(t[times], np.full(K_UQ, emp.min() * 0.6), "kv", ms=6, label="hits")
    ax[0].set(xlabel="t - tCPA (s)", ylabel="position std / error (ft)", title=f"D-optimal, k = {K_UQ}")
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax[1].plot(sd_an, sd_mc, ".", ms=3)
    lim = [0, sd_an.max() * 1.05]
    ax[1].plot(lim, lim, "k-", lw=0.8)
    ax[1].set(xlabel=r"analytic $\sigma_i$ (ft)", ylabel="Monte Carlo std (ft)", title="Check of the sigma map (200 draws)")
    for k, c in zip(K_CAL, ["C0", "C3", "C2"]):
        for trunc, sty in [(False, "s--"), (True, "o-")]:
            d = cal[(cal.placement == "D-optimal") & (cal.k == k) & (cal.dropped_modes == trunc)]
            ax[2].plot(d.level, d.coverage, sty, color=c, ms=4,
                       label=f"k = {k}" + (", + dropped modes" if trunc else ", r modes"))
    ax[2].plot([0.4, 1], [0.4, 1], "k-", lw=0.8)
    ax[2].set(xlabel="nominal coverage", ylabel="actual coverage", title="HMD intervals, D-optimal")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(gp.FIG, "fig4_uncertainty.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
