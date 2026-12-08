"""Fig. rank histogram: posterior rank of the true value over the calibration sites (from code/runs/diag_ranks.json,
written by code/diag_ranks.py). python paper/fig_rank_hist.py -> paper/figures/fig_rank_hist.pdf"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "code", "runs", "diag_ranks.json")))
panels = [("runs/calib", "rank_settle", "(a) Fixed design: final settlement"), ("runs/calib", "rank_ru", "(b) Fixed design: $\\bar r_u$"),
          ("runs/calib_targeted", "rank_settle", "(c) Targeted design: final settlement"), ("runs/calib_targeted", "rank_ru", "(d) Targeted design: $\\bar r_u$")]
# 2 x 2 at 7.0 in wide, so it prints near full size at the journal's 190 mm page width
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
for a, (run, key, title) in zip(ax.flat, panels):
    r = np.array([x[key] for x in D[run]["rows"]])
    a.hist(r, bins=10, range=(0, 1), color="0.65", edgecolor="k", lw=0.6)
    a.axhline(len(r) / 10, ls="--", c="k", lw=0.8)
    a.axvspan(0, 0.05, color="tab:red", alpha=0.12); a.axvspan(0.95, 1, color="tab:red", alpha=0.12)
    a.set_title(title, fontsize=9); a.tick_params(labelsize=8.5)
for a in ax[1]: a.set_xlabel("posterior rank of the true value", fontsize=9)
for a in ax[:, 0]: a.set_ylabel("number of sites", fontsize=9)
fig.tight_layout(); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "fig_rank_hist.pdf")); fig.savefig(os.path.join(HERE, "figures", "fig_rank_hist.png"), dpi=150)
