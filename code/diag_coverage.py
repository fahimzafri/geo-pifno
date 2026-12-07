"""Coverage diagnostic (2026-12-07): is the settlement undercoverage explained by surrogate prediction error?
For each calibration site: surrogate final settlement at the TRUE parameters vs the exact solver (stored test_u),
compared with the posterior band. Reads finished site JSONs only; no MCMC.
Usage: python diag_coverage.py runs/calib_targeted runs/calib
"""
import sys, glob, json
import numpy as np, torch
from config import Config
from fields import KLField
from inverse import site, sensors, load_surrogate
from solver import settlement

cfg = Config(); kl = KLField(cfg); d = np.load("data/consol.npz")
predict = load_surrogate("runs/st2d_full/model.pt", "cpu", keep_on_device=False)
out = {}
for p in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f"{p}/site_0[0-9][0-9].json")):
        r = json.load(open(f)); ck = r["case"]
        case, _, _ = site(cfg, kl, d, ck); _, centre, _, _ = sensors(cfg, case["drain"])
        with torch.no_grad():
            u = predict(torch.tensor(case["log_k_eff"], dtype=torch.float32)[None], torch.tensor(case["drain"])[None],
                        torch.tensor(case["q"], dtype=torch.float32)[None])[0].cpu().numpy()
        s_sur = settlement(cfg, u, case["q"])[-1, centre]
        s_sol = settlement(cfg, d["test_u"][ck].astype(np.float64), case["q"])[-1, centre]
        lo, md, hi = r["settle_final_post_mm"]
        rows.append(dict(case=ck, true_solver=float(s_sol), true_logged=r["settle_final_true_mm"], surrogate_at_truth=float(s_sur),
                         sur_err=float(s_sur - s_sol), post=[lo, md, hi], half90=(hi - lo) / 2,
                         miss=not (lo <= s_sol <= hi), covers_surrogate_truth=bool(lo <= s_sur <= hi),
                         z=float((s_sol - md) / ((hi - lo) / 2 / 1.645))))
    e = np.array([x["sur_err"] for x in rows]); z = np.array([x["z"] for x in rows]); h = np.array([x["half90"] for x in rows])
    resid = np.array([x["true_solver"] - x["post"][1] for x in rows])
    s = dict(n=len(rows), misses=[x["case"] for x in rows if x["miss"]],
             sur_err_rmse_mm=float(np.sqrt((e ** 2).mean())), sur_err_mean_mm=float(e.mean()), sur_err_maxabs_mm=float(abs(e).max()),
             half90_mean_mm=float(h.mean()), corr_surerr_vs_minus_resid=float(np.corrcoef(e, -resid)[0, 1]),
             n_band_covers_surrogate_truth=int(sum(x["covers_surrogate_truth"] for x in rows)),
             truth_check_maxabs_mm=float(max(abs(x["true_solver"] - x["true_logged"]) for x in rows)), rows=rows)
    out[p] = s
    print(p, {k: v for k, v in s.items() if k != "rows"})
    print("   misses:", [(x["case"], round(x["true_solver"]), round(x["surrogate_at_truth"]), [round(v) for v in x["post"]]) for x in rows if x["miss"]])
json.dump(out, open("runs/diag_coverage.json", "w"), indent=1)
