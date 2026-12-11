"""Experiment 2: misspecified prior.

The POD basis and data-driven prior are trained on one encounter geometry (head-on, crossing,
overtaking) or on a pooled sample, all of the same size, and used to reconstruct test
encounters of every geometry from K noisy hits.
Output: results/prior_mismatch.csv, figures/fig5_prior_mismatch.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gappy as gp

K = 6
GEOS = ["head-on", "crossing", "overtaking"]
PLACEMENTS = ["periodic", "D-optimal", "CPA-weighted"]

X, t, test, meta = gp.load()
geo = meta["geometry"]
Xte, geo_te = X[:, test], geo[test]
hmd_te = gp.hmd(Xte)
r = gp.choose_rank(X[:, ~test])
E = np.random.default_rng(gp.SEED).standard_normal(Xte.shape)      # same noise as experiment 1
Y = Xte + gp.SIGMA_N * E


def main():
    rng = np.random.default_rng(gp.SEED)
    n_eq = min(np.sum(~test & (geo == g)) for g in GEOS)
    train_idx = {g: rng.choice(np.where(~test & (geo == g))[0], n_eq, replace=False) for g in GEOS}
    train_idx["pooled"] = rng.choice(np.where(~test)[0], n_eq, replace=False)
    periodic = [np.sort(gp.place_periodic(K, rng)) for _ in range(Xte.shape[1])]   # same for every prior

    rows = []
    for name, idx in train_idx.items():
        Xtr = X[:, idx]
        model = gp.fit_pod(Xtr, r)
        Phi, mu = model["Phi"], model["mu"][:, None]
        proj = gp.rmse(Xte, mu + Phi @ (Phi.T @ (Xte - mu)))
        for place in PLACEMENTS:
            if place == "periodic":
                sets = periodic
            elif place == "D-optimal":
                sets = [np.sort(gp.place_dopt(model, K))] * Xte.shape[1]
            else:
                sets = [np.sort(gp.place_weighted_aopt(model, K, gp.cpa_weights(Xtr)))] * Xte.shape[1]
            Xh = gp.reconstruct(model, sets, Y, t)
            e_x, e_h = gp.rmse(Xte, Xh), np.abs(gp.hmd(Xh) - hmd_te)
            samples = gp.hmd_samples_sets(model, sets, Xh, rng)
            for g in GEOS:
                m = geo_te == g
                cov, width = gp.coverage(samples[m], hmd_te[m], [0.9])[0.9]
                rows.append(dict(train=name, test=g, placement=place, rmse_ft=np.median(e_x[m]),
                                 hmd_err_ft=np.median(e_h[m]), coverage90=cov, width90_ft=width,
                                 projection_rmse_ft=np.median(proj[m])))
    df = pd.DataFrame(rows)
    os.makedirs(gp.RES, exist_ok=True)
    df.to_csv(os.path.join(gp.RES, "prior_mismatch.csv"), index=False, float_format="%.3f")
    for col in ["projection_rmse_ft", "rmse_ft", "hmd_err_ft", "coverage90"]:
        print(col)
        print(df.pivot_table(index=["placement", "train"], columns="test", values=col).round(2).to_string())

    # heatmaps for periodic hits: rows = training set, columns = test geometry
    trains = list(train_idx)
    cols = [("rmse_ft", "median RMSE (ft)", "{:.0f}"), ("hmd_err_ft", "median |HMD error| (ft)", "{:.0f}"),
            ("coverage90", "coverage of 90% HMD interval", "{:.2f}")]
    d = df[df.placement == "periodic"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for j, (col, title, fmt) in enumerate(cols):
        M = d.pivot(index="train", columns="test", values=col).loc[trains, GEOS].values
        cmap = "RdBu" if col == "coverage90" else "viridis"
        kw = dict(vmin=0.7, vmax=1.1) if col == "coverage90" else {}
        ax[j].imshow(M, cmap=cmap, aspect="auto", **kw)
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                ax[j].text(b, a, fmt.format(M[a, b]), ha="center", va="center", fontsize=8,
                           color="k" if col == "coverage90" else "w")
        ax[j].set(xticks=range(3), xticklabels=GEOS, yticks=range(len(trains)), yticklabels=trains,
                  title=title, xlabel="test geometry")
    ax[0].set_ylabel("prior trained on")
    fig.tight_layout()
    fig.savefig(os.path.join(gp.FIG, "fig5_prior_mismatch.png"), dpi=200)


if __name__ == "__main__":
    main()
