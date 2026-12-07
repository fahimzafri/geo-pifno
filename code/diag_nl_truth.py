"""Nonlinear back-analysis diagnostic: misfit of the monotone surrogate at the TRUE inputs (true ln k field and Cc) against
the same noisy synthetic observations, versus misfit at posterior draws. If truth fits worse than the posterior, the surrogate
(or the KL truncation) cannot reproduce the site and the posterior is biased; if truth fits better, the sampler missed a mode.

python diag_nl_truth.py [RUN_DIR]  ->  RUN_DIR/diag_truth.json   (default RUN_DIR = runs/inverse_nl)
"""
import glob, json, sys
import numpy as np
import torch
from config import Config
from fields import KLField
from inverse import sensors, SIG_S, SIG_U
from inverse_nl import load_nl, site, settle_batch, cc_of

torch.set_num_threads(2)
cfg = Config(); kl = KLField(cfg); d = np.load("data/nl.npz"); predict = load_nl("runs/nl_mono2d/model.pt")
RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/inverse_nl"
out = {}
for f in sorted(glob.glob(f"{RUN}/site_[0-9][0-9][0-9].json")):
    r = json.load(open(f)); ck = r["case"]; a_tobs = r["t_obs"]
    rng = np.random.default_rng(321 + ck)                                  # same noise as inverse_nl.run
    c = site(cfg, kl, d, ck); it_obs = np.nonzero(cfg.times <= a_tobs)[0]
    plates, centre, pr, pc = sensors(cfg, c["drain"])
    obs_s = c["s"][np.ix_(it_obs, plates)] + SIG_S * rng.standard_normal((len(it_obs), len(plates)))
    obs_u = c["u"][it_obs][:, pr, pc] + SIG_U * rng.standard_normal((len(it_obs), 3))
    sig_s, sig_u = r["sig_s_used"], r["sig_u_used"]
    q_t = torch.tensor(c["q"], dtype=torch.float32); drain_t = torch.tensor(c["drain"])
    smear_t = torch.tensor(c["smear"], dtype=torch.float32); phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32)

    def misfit(lk, Cc):
        with torch.no_grad():
            u = predict(lk, drain_t.expand(len(lk), -1, -1), q_t.expand(len(lk), -1), Cc); s = settle_batch(cfg, u, q_t, Cc)
        rs = (s[:, it_obs][:, :, plates] - torch.tensor(obs_s, dtype=torch.float32)) / sig_s
        ru = (u[:, it_obs][:, :, pr, pc] - torch.tensor(obs_u, dtype=torch.float32)) / sig_u
        return (0.5 * (rs ** 2).flatten(1).sum(1)).numpy(), (0.5 * (ru ** 2).flatten(1).sum(1)).numpy(), s[:, -1, centre].numpy()
    # truth: exact field and Cc through the surrogate; also the solver itself (noise only)
    ps_t, pu_t, sf_t = misfit(torch.tensor(c["log_k_eff"])[None], torch.tensor([c["Cc"]], dtype=torch.float32))
    sol_s = 0.5 * (((c["s"][np.ix_(it_obs, plates)] - obs_s) / sig_s) ** 2).sum(); sol_u = 0.5 * (((c["u"][it_obs][:, pr, pc] - obs_u) / sig_u) ** 2).sum()
    # truth projected on the KL basis (what the sampler can reach)
    base = cfg.log_k_mean + np.log(c["sr"]) * c["smear"]
    xi = np.linalg.lstsq((kl.phi * np.sqrt(kl.lam)) * cfg.log_k_std, (c["log_k_eff"] - base).ravel(), rcond=None)[0]
    lk_p = torch.tensor((base.ravel() + cfg.log_k_std * (kl.phi * np.sqrt(kl.lam)) @ xi).reshape(cfg.nz, cfg.nx), dtype=torch.float32)[None]
    ps_k, pu_k, sf_k = misfit(lk_p, torch.tensor([c["Cc"]], dtype=torch.float32))
    z = torch.tensor(np.load(f.replace(".json", "_chains.npz"))["z"]).reshape(-1, cfg.n_kl + 1)
    z = z[torch.randperm(len(z), generator=torch.Generator().manual_seed(0))[:256]]
    lk = cfg.log_k_mean + cfg.log_k_std * (z[:, :cfg.n_kl] @ phi.T).reshape(len(z), cfg.nz, cfg.nx) + np.log(c["sr"]) * smear_t
    ps_p, pu_p, _ = misfit(lk, cc_of(z[:, cfg.n_kl]))
    n_obs = obs_s.size + obs_u.size
    out[ck] = dict(n_obs=n_obs, solver_truth=float(sol_s + sol_u), surrogate_truth=float(ps_t[0] + pu_t[0]),
                   surrogate_truth_settle=float(ps_t[0]), surrogate_truth_pp=float(pu_t[0]),
                   surrogate_truth_KLproj=float(ps_k[0] + pu_k[0]), post_median=float(np.median(ps_p + pu_p)), post_min=float((ps_p + pu_p).min()),
                   surrogate_final_settle_at_truth_mm=float(sf_t[0]), solver_final_settle_mm=float(c["s"][-1, centre]),
                   Cc_true=c["Cc"], Cc_post=r["Cc_post"], settle_post=r["settle_final_post_mm"])
    o = out[ck]
    print(f"site {ck}: misfit  solver@truth {o['solver_truth']:.0f} | surrogate@truth {o['surrogate_truth']:.0f} "
          f"(settle {o['surrogate_truth_settle']:.0f}, pp {o['surrogate_truth_pp']:.0f}) | KL-proj truth {o['surrogate_truth_KLproj']:.0f} | "
          f"posterior median {o['post_median']:.0f} min {o['post_min']:.0f}  (n_obs {n_obs}) | final settle: solver {o['solver_final_settle_mm']:.0f} "
          f"surrogate@truth {o['surrogate_final_settle_at_truth_mm']:.0f}", flush=True)
json.dump(out, open(f"{RUN}/diag_truth.json", "w"), indent=1)
