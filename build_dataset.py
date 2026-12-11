"""Build the encounter snapshot dataset from the raw LLTEM files.

Draws a geometry-stratified sample from the encounter info table, reads the ownship and
intruder state files from the zip archive, and keeps the relative position of the intruder
over t = tCPA-60 ... tCPA+60 s (1 Hz). Output: data/lltem_windows.npz
"""
import io
import os
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LLTEM_DIR = os.path.join(HERE, "..", "..", "LLTEM_project")
INFO = os.path.join(LLTEM_DIR, "terminal_encounter_info_20200630.csv")
ZIP = os.path.join(LLTEM_DIR, "terminal_encounter_state_data_20200630.zip")
OUT = os.path.join(HERE, "data", "lltem_windows.npz")

N_PER_CLASS = 2000
TEST_FRAC = 0.2
HALF = 60                      # half window (s)
SEED = 570


def geometry(own_trk, int_trk):
    # same rule as Paper 1: head-on |dtrack| > 135 deg, overtaking < 45 deg, else crossing
    d = np.abs((int_trk - own_trk + 180) % 360 - 180)
    return np.where(d > 135, "head-on", np.where(d < 45, "overtaking", "crossing"))


def read_states(zf, kind, eid):
    # columns: time_s, ..., x_ft (6), y_ft (7), alt_ft (8); rows end with a trailing comma
    folder = f"encounters_{(eid - 1) // 1000 * 1000 + 1:06d}"
    raw = zf.read(f"{folder}/{kind}states_{eid:06d}.csv")
    return np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, usecols=(0, 6, 7, 8))


def main():
    info = pd.read_csv(INFO, skipinitialspace=True)
    info.columns = info.columns.str.strip()
    info["geometry"] = geometry(info["own_trk_angle"].values, info["int_trk_angle"].values)
    info = info[info["tcpa"] >= HALF]          # need 60 s of history before CPA

    rng = np.random.default_rng(SEED)
    rows = []
    with zipfile.ZipFile(ZIP) as zf:
        for g in ["head-on", "crossing", "overtaking"]:
            pool = info[info["geometry"] == g].sample(frac=1, random_state=SEED)
            kept = 0
            for _, r in pool.iterrows():
                eid, tc = int(r["id"]), int(round(r["tcpa"]))
                own, intr = read_states(zf, "own", eid), read_states(zf, "int", eid)
                if own.shape != intr.shape or not np.allclose(own[:, 0], np.arange(len(own))):
                    continue
                if tc - HALF < 0 or tc + HALF >= len(own):
                    continue
                w = slice(tc - HALF, tc + HALF + 1)
                rel = (intr[w, 1:] - own[w, 1:]).T          # 3 x 121: x, y, z (ft)
                rows.append((eid, g, int(r["int_intent"]), r["hmd_ft"], r["vmd_ft"], r["tcpa"], rel))
                kept += 1
                if kept == N_PER_CLASS:
                    break

    ids, geo, intent, hmd_info, vmd_info, tcpa, X = map(np.array, zip(*rows))
    test = np.zeros(len(ids), bool)
    for g in np.unique(geo):                  # stratified train/test split
        idx = np.where(geo == g)[0]
        test[rng.choice(idx, int(TEST_FRAC * len(idx)), replace=False)] = True

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X=X.astype(np.float32), ids=ids, geometry=geo, int_intent=intent,
                        hmd_info=hmd_info, vmd_info=vmd_info, tcpa=tcpa, test=test,
                        t=np.arange(-HALF, HALF + 1))
    print(f"saved {len(ids)} encounters ({test.sum()} test) to {OUT}")


if __name__ == "__main__":
    main()
