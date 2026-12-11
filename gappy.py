"""Gappy POD reconstruction, hit placement and uncertainty for LLTEM encounter snapshots.

A snapshot is x = [rel_x(t); rel_y(t); rel_z(t)] (ft), t = -60..60 s, so n = 3*121.
A "hit" is one surveillance report: x, y and z at one time, i.e. three rows of x.
"""
import os

import numpy as np
import scipy.linalg

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "lltem_windows.npz")
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
T = 121
SIGMA_N = 100.0          # measurement noise per coordinate (ft)
SEED = 570


def load():
    d = np.load(DATA)
    X = d["X"].reshape(len(d["X"]), -1).T.astype(float)        # n x N
    meta = {k: d[k] for k in ["ids", "geometry", "int_intent", "hmd_info"]}
    return X, d["t"].astype(float), d["test"], meta


def hit_rows(times):
    times = np.asarray(times, int)
    return np.concatenate([times, times + T, times + 2 * T])


def per_time(v):
    """Sum an n-vector of variances over x, y, z -> one value per time."""
    return v.reshape(3, T).sum(axis=0)


def hmd(X):
    """Horizontal miss distance: minimum horizontal range over the window."""
    return np.hypot(X[:T], X[T:2 * T]).min(axis=0)


def rmse(X, Xh):
    return np.sqrt(np.mean((X - Xh) ** 2, axis=0))


# ------------------------------------------------------------------ representation
def fit_pod(Xtr, r, sigma_n=SIGMA_N):
    m = Xtr.shape[1]
    mu = Xtr.mean(axis=1)
    U, s, _ = np.linalg.svd(Xtr - mu[:, None], full_matrices=False)
    std = s / np.sqrt(m - 1)                         # data-driven prior std of each mode
    trunc_var = U[:, r:] ** 2 @ std[r:] ** 2         # variance left in the dropped modes
    eta = np.sqrt(sigma_n ** 2 + trunc_var.mean())   # noise + truncation, as in HW3
    return dict(mu=mu, U=U, s=s, std=std, r=r, Phi=U[:, :r], S=std[:r],
                trunc_var=trunc_var, eta=eta, sigma_n=sigma_n)


def choose_rank(Xtr, sigma_n=SIGMA_N):
    """Smallest r whose truncation error (RMS per entry) is below the measurement noise."""
    model = fit_pod(Xtr, 1, sigma_n)
    tail = np.cumsum((model["std"] ** 2)[::-1])[::-1] / Xtr.shape[0]   # tail[r] = mean trunc var
    return int(np.argmax(np.sqrt(tail) < sigma_n))


# ------------------------------------------------------------------ estimation
def precision(model, rows):
    Th = model["Phi"][rows]
    return Th, np.diag(model["S"] ** -2) + Th.T @ Th / model["eta"] ** 2


def map_estimate(model, rows, Y):
    Th, A = precision(model, rows)
    a = np.linalg.solve(A, Th.T @ (Y[rows] - model["mu"][rows, None])) / model["eta"] ** 2
    return model["mu"][:, None] + model["Phi"] @ a


def ls_estimate(model, rows, Y):
    a = np.linalg.lstsq(model["Phi"][rows], Y[rows] - model["mu"][rows, None], rcond=None)[0]
    return model["mu"][:, None] + model["Phi"] @ a


def cv_estimate(times, Y, t):
    """Constant relative velocity: straight-line fit to the hits, per axis."""
    Xh = np.empty_like(Y)
    for c in range(3):
        b1, b0 = np.polyfit(t[times], Y[np.asarray(times) + c * T], 1)
        Xh[c * T:(c + 1) * T] = np.outer(t, b1) + b0
    return Xh


def group_sets(sets):
    """Group encounters that share the same hit times: [(times, column indices), ...]."""
    g = {}
    for j, s in enumerate(sets):
        g.setdefault(tuple(s), []).append(j)
    return [(np.array(s), idx) for s, idx in g.items()]


def reconstruct(model, sets, Y, t, est="MAP"):
    """Reconstruct each column of Y from its own hit times (sets[j])."""
    Xh = np.empty_like(Y)
    for s, idx in group_sets(sets):
        rows = hit_rows(s)
        if est == "MAP":
            Xh[:, idx] = map_estimate(model, rows, Y[:, idx])
        elif est == "LS":
            Xh[:, idx] = ls_estimate(model, rows, Y[:, idx])
        else:
            Xh[:, idx] = cv_estimate(s, Y[:, idx], t)
    return Xh


# ------------------------------------------------------------------ uncertainty
def noise_sigma(model, rows):
    """Lecture uncertainty map: sigma_i = eta * ||B_i||, B = Phi A^-1 Theta^T / eta^2."""
    Th, A = precision(model, rows)
    B = model["Phi"] @ np.linalg.solve(A, Th.T) / model["eta"] ** 2
    return model["eta"] * np.sqrt(np.sum(B ** 2, axis=1))


def posterior_sigma(model, rows, trunc=True):
    """Pointwise posterior std of the state, optionally adding the dropped modes' prior variance."""
    _, A = precision(model, rows)
    Phi = model["Phi"]
    v = np.einsum("ir,rs,is->i", Phi, np.linalg.inv(A), Phi)
    return np.sqrt(v + model["trunc_var"] if trunc else v)


def hmd_samples(model, rows, Xh, rng, n_samples=400, trunc=True):
    """Posterior samples of HMD for each column of Xh (N x n_samples)."""
    _, A = precision(model, rows)
    L = np.linalg.cholesky(np.linalg.inv(A))
    D = model["Phi"] @ L @ rng.standard_normal((model["r"], n_samples))
    if trunc:
        r = model["r"]
        D += model["U"][:, r:] @ (model["std"][r:, None] * rng.standard_normal((len(model["std"]) - r, n_samples)))
    return np.array([hmd(Xh[:, [j]] + D) for j in range(Xh.shape[1])])


def hmd_samples_sets(model, sets, Xh, rng, n_samples=400, trunc=True):
    samples = np.empty((Xh.shape[1], n_samples))
    for s, idx in group_sets(sets):
        samples[idx] = hmd_samples(model, hit_rows(s), Xh[:, idx], rng, n_samples, trunc)
    return samples


def coverage(samples, truth, levels):
    out = {}
    for q in levels:
        lo, hi = np.percentile(samples, [50 - 50 * q, 50 + 50 * q], axis=1)
        out[q] = (float(np.mean((truth >= lo) & (truth <= hi))), float(np.median(hi - lo)))
    return out


# ------------------------------------------------------------------ hit placement
def place_periodic(k, rng):
    """Equally spaced hits with a random phase (a sensor with a fixed update interval)."""
    return np.floor(rng.uniform(0, T / k) + np.arange(k) * T / k).astype(int)


def place_random(k, rng):
    return np.sort(rng.choice(T, k, replace=False))


def place_qr(model, k):
    """QR pivots on Phi^T (then Phi Phi^T beyond r), each pivot mapped to its time."""
    Phi = model["Phi"]
    piv = np.concatenate([scipy.linalg.qr(Phi.T, pivoting=True)[2][:model["r"]],
                          scipy.linalg.qr(Phi @ Phi.T, pivoting=True)[2]])
    times = []
    for p in piv:
        if p % T not in times:
            times.append(p % T)
        if len(times) == k:
            break
    return np.array(times)


def place_dopt(model, k):
    """Greedy D-optimal: each hit maximizes log det of the posterior precision."""
    eta = model["eta"]
    G = model["Phi"].reshape(3, T, -1).transpose(1, 0, 2)       # T x 3 x r
    Ainv = np.diag(model["S"] ** 2)
    times = []
    for _ in range(k):
        M = np.einsum("tir,rs,tjs->tij", G, Ainv, G) / eta ** 2
        gain = np.linalg.slogdet(np.eye(3) + M)[1]
        gain[times] = -np.inf
        tn = int(np.argmax(gain))
        times.append(tn)
        g = G[tn]
        Ainv = Ainv - Ainv @ g.T @ np.linalg.solve(eta ** 2 * np.eye(3) + g @ Ainv @ g.T, g @ Ainv)
    return np.array(times)


def cpa_weights(Xtr):
    """Weights on the horizontal position at each time, proportional to how often CPA occurs there."""
    f = np.bincount(np.hypot(Xtr[:T], Xtr[T:2 * T]).argmin(axis=0), minlength=T) / Xtr.shape[1]
    return np.concatenate([f, f, np.zeros(T)])


def place_weighted_aopt(model, k, w):
    """Greedy weighted A-optimal: each hit minimizes sum_i w_i * posterior variance_i."""
    eta = model["eta"]
    G = model["Phi"].reshape(3, T, -1).transpose(1, 0, 2)
    C = model["Phi"].T @ (w[:, None] * model["Phi"])
    Ainv = np.diag(model["S"] ** 2)
    times = []
    for _ in range(k):
        M = eta ** 2 * np.eye(3) + np.einsum("tir,rs,tjs->tij", G, Ainv, G)
        P = np.einsum("tir,rs,tjs->tij", G, Ainv @ C @ Ainv, G)
        gain = np.trace(np.linalg.solve(M, P), axis1=1, axis2=2)       # variance removed by each hit
        gain[times] = -np.inf
        tn = int(np.argmax(gain))
        times.append(tn)
        g = G[tn]
        Ainv = Ainv - Ainv @ g.T @ np.linalg.solve(eta ** 2 * np.eye(3) + g @ Ainv @ g.T, g @ Ainv)
    return np.array(times)


def place_maxsigma(model, k):
    """HW3 rule: first hit at the largest prior variance, then at the max of the sigma map."""
    times = [int(np.argmax(per_time(model["Phi"] ** 2 @ model["S"] ** 2)))]
    while len(times) < k:
        sig = per_time(noise_sigma(model, hit_rows(times)) ** 2)
        sig[times] = -1
        times.append(int(np.argmax(sig)))
    return np.array(times)
