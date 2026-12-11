# ME 570 Final Project: Sampling Design for Sparse Reconstruction of Terminal-Area Encounters

Requires Python 3 with numpy, scipy, pandas and matplotlib. The raw LLTEM V1.0 files
(`terminal_encounter_info_20200630.csv`, `terminal_encounter_state_data_20200630.zip`) are
expected in `../../LLTEM_project/`; change `LLTEM_DIR` in `build_dataset.py` if they are elsewhere.

Run in this order (all scripts use fixed seeds):

| Script | Output |
|---|---|
| `python build_dataset.py` | `data/lltem_windows.npz`: 6,000 encounters, 4,800 train / 1,200 test |
| `python baseline.py` | Figure 1, `results/baseline.json` |
| `python sampling_design.py` | Figures 2–4, `results/sampling_design.csv`, `calibration.csv`, `noise_sensitivity.csv`, `rank_check.csv`, `sampling_design.json` |
| `python prior_mismatch.py` | Figure 5, `results/prior_mismatch.csv` |

`gappy.py` holds the shared methods: POD, least squares and MAP estimates, hit placement,
uncertainty maps and posterior intervals.
