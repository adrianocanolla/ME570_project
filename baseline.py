"""Baseline: the course gappy POD experiment on held-out LLTEM encounters.

Point sensors (single entries of x), QR vs random placement, least squares vs MAP with the
data-driven prior. Noiseless measurements; eta = truncation RMS, as in HW3.
Output: figures/fig1_baseline.png, results/baseline.json
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

import gappy as gp

X, t, test, meta = gp.load()
Xtr, Xte = X[:, ~test], X[:, test]
r = gp.choose_rank(Xtr)
model = gp.fit_pod(Xtr, r, sigma_n=0.0)
rng = np.random.default_rng(gp.SEED)

energy = np.cumsum(model["s"] ** 2) / np.sum(model["s"] ** 2)
piv_small = scipy.linalg.qr(model["Phi"].T, pivoting=True)[2]
piv_big = scipy.linalg.qr(model["Phi"] @ model["Phi"].T, pivoting=True)[2]

ps = [5, 10, 15, 20, 30, 45, 60]
n_rand = 20
res = {k: [] for k in ["QR-LS", "QR-MAP", "rand-LS", "rand-MAP"]}
for p in ps:
    qr_rows = piv_small[:p] if p <= r else piv_big[:p]
    rand_rows = [rng.choice(len(X), p, replace=False) for _ in range(n_rand)]
    for est, f in [("LS", gp.ls_estimate), ("MAP", gp.map_estimate)]:
        res[f"QR-{est}"].append(float(np.median(gp.rmse(Xte, f(model, qr_rows, Xte)))))
        e = np.concatenate([gp.rmse(Xte, f(model, rows, Xte)) for rows in rand_rows])
        res[f"rand-{est}"].append(float(np.median(e)))

proj = float(np.median(gp.rmse(Xte, model["mu"][:, None] + model["Phi"] @ (model["Phi"].T @ (Xte - model["mu"][:, None])))))

out = {"n_train": int(Xtr.shape[1]), "n_test": int(Xte.shape[1]), "r": r,
       "modes_99": int(np.argmax(energy >= 0.99) + 1), "modes_9999": int(np.argmax(energy >= 0.9999) + 1),
       "eta_ft": float(model["eta"]), "projection_rmse_ft": proj, "p": ps, "median_rmse_ft": res}
os.makedirs(gp.RES, exist_ok=True)
json.dump(out, open(os.path.join(gp.RES, "baseline.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

os.makedirs(gp.FIG, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
k = np.arange(1, 41)
ax[0].semilogy(k, model["s"][:40] / model["s"][0], "k.")
ax[0].axvline(r, color="gray", ls=":", lw=0.8)
ax[0].set(xlabel="mode index", ylabel=r"$\sigma_k/\sigma_1$", title="Singular values (training encounters)")
for name, sty in [("QR-LS", "C3o-"), ("rand-LS", "C3s--"), ("QR-MAP", "C0o-"), ("rand-MAP", "C0s--")]:
    ax[1].semilogy(ps, res[name], sty, label=name)
ax[1].axhline(proj, color="k", lw=0.8, label="projection onto r modes")
ax[1].axvline(r, color="gray", ls=":", lw=0.8)
ax[1].set(xlabel="number of point sensors p", ylabel="median RMSE (ft)", title=f"Gappy reconstruction, r = {r}",
          ylim=(proj / 2, None))
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(gp.FIG, "fig1_baseline.png"), dpi=200)
