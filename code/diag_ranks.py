"""Rank of the truth within each site's posterior (2026-12-07), from saved chains: final settlement (centre) and r_u at
t_decide. Uniform ranks <=> calibrated; U-shape <=> bands too narrow; slope <=> bias. Forward passes only, no MCMC.
Usage: python diag_ranks.py runs/calib_targeted runs/calib   -> runs/diag_ranks.json, paper/figs/rank_hist.pdf"""
import sys, glob, json, os
import numpy as np, torch
from config import Config
from fields import KLField
from inverse import site, sensors
from fno3d import load_surrogate
from solver import settlement
from progress_file import Progress

dev = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = Config(); kl = KLField(cfg); d = np.load("data/consol.npz")
predict = load_surrogate("runs/st2d_full/model.pt", dev, keep_on_device=True)
phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32).to(dev)
out = {}
files = {p: sorted(glob.glob(f"{p}/site_0[0-9][0-9].json")) for p in sys.argv[1:]}
prog = Progress("diag_ranks", "Diagnostic: posterior rank of truth", sum(len(v) for v in files.values()), "site"); n_done = 0
for p in sys.argv[1:]:
    rows = []
    for f in files[p]:
        r = json.load(open(f)); ck = r["case"]
        case, smear, sr = site(cfg, kl, d, ck); plates, centre, pr, pc = sensors(cfg, case["drain"])
        xi = torch.tensor(np.load(f"{p}/site_{ck:03d}_chains.npz")["xi"].reshape(-1, cfg.n_kl), dtype=torch.float32)
        q = torch.tensor(case["q"], dtype=torch.float32).to(dev); dr = torch.tensor(case["drain"]).to(dev)
        sm = torch.tensor(smear, dtype=torch.float32).to(dev)
        itd = int(np.argmin(np.abs(cfg.times - r["t_decide"])))
        sf, ru = [], []
        with torch.no_grad():
            for i in range(0, len(xi), 256):
                x = xi[i:i + 256].to(dev); C = x.shape[0]
                lk = cfg.log_k_mean + cfg.log_k_std * (x @ phi.T).reshape(C, cfg.nz, cfg.nx) + np.log(sr) * sm
                u = predict(lk, dr.expand(C, -1, -1), q.expand(C, -1))
                s = 1000 * cfg.mv * (q[None, :, None, None] - u).sum(2) * cfg.dz
                sf.append(s[:, -1, centre].cpu()); ru.append((u[:, itd][:, pr, pc].mean(1) / max(float(q[itd]), 1e-6)).cpu())
        sf = torch.cat(sf).numpy(); ru = torch.cat(ru).numpy()
        st = float(settlement(cfg, d["test_u"][ck].astype(np.float64), case["q"])[-1, centre])
        rows.append(dict(case=ck, n_draws=len(sf), rank_settle=float((sf < st).mean()), rank_ru=float((ru < r["ru_true"]).mean()),
                         pct_check_settle=[float(v) for v in np.percentile(sf, [5, 50, 95])], logged_settle=r["settle_final_post_mm"]))
        n_done += 1; prog.update(n_done, f"{os.path.basename(p)} site {ck}")
    rs = np.array([x["rank_settle"] for x in rows]); rr = np.array([x["rank_ru"] for x in rows])
    def tails(a): return dict(below5=int((a < .05).sum()), above95=int((a > .95).sum()), in_25_75=int(((a >= .25) & (a <= .75)).sum()),
                              hist10=np.histogram(a, bins=10, range=(0, 1))[0].tolist())
    out[p] = dict(n=len(rows), settle=tails(rs), ru=tails(rr),
                  pct_check_maxabs_mm=float(max(abs(np.array(x["pct_check_settle"]) - np.array(x["logged_settle"])).max() for x in rows)), rows=rows)
    print(p, {k: v for k, v in out[p].items() if k != "rows"}, flush=True)
json.dump(out, open("runs/diag_ranks.json", "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
os.makedirs("../paper/figs", exist_ok=True)
fig, ax = plt.subplots(2, len(out), figsize=(4 * len(out), 5), squeeze=False)
for j, (p, s) in enumerate(out.items()):
    for i, key in enumerate(["rank_settle", "rank_ru"]):
        a = [x[key] for x in s["rows"]]
        ax[i, j].hist(a, bins=10, range=(0, 1), color="0.5", edgecolor="k"); ax[i, j].axhline(len(a) / 10, ls="--", c="k")
        ax[i, j].set_title(f"{os.path.basename(p)}: {'final settlement' if i == 0 else 'r_u at decision'}", fontsize=9)
        ax[i, j].set_xlabel("posterior rank of truth")
fig.tight_layout(); fig.savefig("../paper/figs/rank_hist.pdf")
