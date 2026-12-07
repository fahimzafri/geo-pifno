"""Bayesian back-analysis for the NONLINEAR large-strain problem with the monotone operator.

Unknowns: KL coefficients xi of ln k0 AND the compression index Cc. Cc = lo + (hi - lo) * Phi(eta) with
eta ~ N(0, 1), so the prior on Cc is uniform on the training range and the joint prior on (xi, eta) is
standard normal: pCN applies unchanged. Synthetic monitoring = nonlinear solver output stored in the test
set (settlement plates from large-strain kinematics, piezometers), plus noise.

python inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --cases 0-9 --model_err --out runs/inverse_nl
"""
import argparse, json, os, time
import numpy as np
import torch
from config import Config
from fields import KLField, drain_layout
from fno3d import SpaceTimeOperator
from nl_solver import NLParams, solve_nl
from make_nl_dataset import CC_RANGE
from train_nl import CC_MID, CC_HALF
from inverse import parse_range, sensors, SIG_S, SIG_U, RU_THRESHOLDS

LO, HI = CC_RANGE


def load_nl(path):
    cfg = Config(); ck = torch.load(path, map_location="cpu")
    m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck["backbone"], n_extra=1)
    m.load_state_dict(ck["model"]); m.eval()
    st = ck["stats"]
    return lambda lk, dr, q, cc: m((lk - st["mu"]) / st["sd"], dr, q, ((cc - CC_MID) / CC_HALF)[:, None])


def settle_batch(cfg, u, q, Cc, P=NLParams):
    """Large-strain settlement (mm), vectorised over the batch. u (B, nt, nz, nx), q (nt,), Cc (B,)."""
    z = (torch.arange(cfg.nz, dtype=torch.float32) + 0.5) * cfg.dz
    s0 = (P.sigma_top + P.gamma_sub * z)[None, None, :, None]
    e0 = P.e_ref - Cc[:, None, None, None] * torch.log10(s0 / 10.0)
    hs = cfg.dz / (1 + e0)
    sig = (s0 + q[None, :, None, None] - u).clamp(min=1e-3)
    e = e0 - Cc[:, None, None, None] * torch.log10(sig / s0)
    return 1000.0 * (cfg.dz - hs * (1 + e)).sum(2)                 # (B, nt, nx)


def cc_of(eta):
    return LO + (HI - LO) * 0.5 * (1 + torch.erf(eta / np.sqrt(2)))


def site(cfg, kl, d, ck):
    drain, smear = drain_layout(cfg, d["test_spacing"][ck], d["test_depth_frac"][ck])
    return dict(log_k_eff=d["test_log_k_eff"][ck].astype(np.float32), drain=drain, smear=smear, sr=d["test_smear_ratio"][ck],
                q=d["test_q"][ck].astype(np.float32), Cc=float(d["test_Cc"][ck]), u=d["test_u"][ck], s=d["test_s"][ck])


def model_error(cfg, kl, d, predict, cases, t_obs):
    it_obs = np.nonzero(cfg.times <= t_obs)[0]; es, eu = [], []
    for ck in cases:
        c = site(cfg, kl, d, ck); plates, _, pr, pc = sensors(cfg, c["drain"])
        with torch.no_grad():
            u = predict(torch.tensor(c["log_k_eff"])[None], torch.tensor(c["drain"])[None],
                        torch.tensor(c["q"])[None], torch.tensor([c["Cc"]], dtype=torch.float32))
            s = settle_batch(cfg, u, torch.tensor(c["q"]), torch.tensor([c["Cc"]], dtype=torch.float32))[0].numpy()
        es.append((s - c["s"])[np.ix_(it_obs, plates)].ravel()); eu.append((u[0].numpy() - c["u"])[it_obs][:, pr, pc].ravel())
    es, eu = np.concatenate(es), np.concatenate(eu)
    return dict(sig_model_s=float(np.sqrt((es ** 2).mean())), sig_model_u=float(np.sqrt((eu ** 2).mean())),
                bias_s=float(es.mean()), bias_u=float(eu.mean()), n_cases=len(cases))


def run(cfg, kl, d, ck, predict, a, merr, seed=321):
    rng = np.random.default_rng(seed + ck); torch.manual_seed(seed + ck)
    c = site(cfg, kl, d, ck); q = c["q"]
    it_obs = np.nonzero(cfg.times <= a.t_obs)[0]
    plates, centre, pr, pc = sensors(cfg, c["drain"])
    obs_s = c["s"][np.ix_(it_obs, plates)] + SIG_S * rng.standard_normal((len(it_obs), len(plates)))
    obs_u = c["u"][it_obs][:, pr, pc] + SIG_U * rng.standard_normal((len(it_obs), 3))
    sig_s, sig_u = SIG_S, SIG_U
    if merr:
        sig_s = float(np.hypot(SIG_S, merr["sig_model_s"])); sig_u = float(np.hypot(SIG_U, merr["sig_model_u"]))
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32)
    smear_t = torch.tensor(c["smear"], dtype=torch.float32); drain_t = torch.tensor(c["drain"])
    q_t = torch.tensor(q, dtype=torch.float32)
    os_t, ou_t = torch.tensor(obs_s, dtype=torch.float32), torch.tensor(obs_u, dtype=torch.float32)
    nk = cfg.n_kl

    @torch.no_grad()
    def forward(z):
        C = z.shape[0]; xi, eta = z[:, :nk], z[:, nk]
        lk = cfg.log_k_mean + cfg.log_k_std * (xi @ phi.T).reshape(C, cfg.nz, cfg.nx) + np.log(c["sr"]) * smear_t
        Cc = cc_of(eta)
        u = predict(lk, drain_t.expand(C, -1, -1), q_t.expand(C, -1), Cc)
        return u, settle_batch(cfg, u, q_t, Cc), lk, Cc

    def nll(z):
        u, s, _, _ = forward(z)
        rs = (s[:, it_obs][:, :, plates] - os_t) / sig_s
        ru = (u[:, it_obs][:, :, pr, pc] - ou_t) / sig_u
        return 0.5 * (rs ** 2).sum((1, 2)) + 0.5 * (ru ** 2).sum((1, 2))

    C = a.chains; z = torch.randn(C, nk + 1); cur = nll(z)
    beta = torch.full((C,), 0.2); acc_h, samples = [], []; t0 = time.time()
    for it in range(a.iters):
        prop = torch.sqrt(1 - beta[:, None] ** 2) * z + beta[:, None] * torch.randn(C, nk + 1)
        pp = nll(prop); acc = torch.rand(C).log() < (cur - pp)
        z[acc] = prop[acc]; cur[acc] = pp[acc]; acc_h.append(acc.float().mean().item())
        if it < a.burn:
            beta = torch.clamp(beta * torch.exp(0.05 * (acc.float() - 0.25)), 0.01, 1.0)
        elif it % 10 == 0:
            samples.append(z.clone())
    t_mcmc = time.time() - t0
    post = torch.cat(samples)
    outs = [forward(post[i:i + 100]) for i in range(0, len(post), 100)]
    u_p, s_p, lk_p, Cc_p = (torch.cat([o[j] for o in outs]) for j in range(4))
    g = torch.Generator().manual_seed(seed)
    prior = torch.randn(len(post), nk + 1, generator=g)
    outs = [forward(prior[i:i + 100]) for i in range(0, len(prior), 100)]
    s_pr = torch.cat([o[1] for o in outs])
    itd = int(np.argmin(np.abs(cfg.times - a.t_decide)))
    ru_post = (u_p[:, itd][:, pr, pc].mean(1) / max(q[itd], 1e-6)).numpy()
    ru_true = float(c["u"][itd][pr, pc].mean() / max(q[itd], 1e-6))
    sf, sf_pr = s_p[:, -1, centre].numpy(), s_pr[:, -1, centre].numpy()
    return dict(case=ck, Cc_true=c["Cc"], Cc_post=[float(v) for v in np.percentile(Cc_p.numpy(), [5, 50, 95])],
                settle_final_true_mm=float(c["s"][-1, centre]),
                settle_final_prior_mm=[float(v) for v in np.percentile(sf_pr, [5, 50, 95])],
                settle_final_post_mm=[float(v) for v in np.percentile(sf, [5, 50, 95])],
                settle_final_post_q25_75=[float(v) for v in np.percentile(sf, [25, 75])],
                ru_true=ru_true, ru_post_pct=[float(v) for v in np.percentile(ru_post, [5, 25, 50, 75, 95])],
                P_safe_post_by_thr={str(t): float((ru_post < t).mean()) for t in RU_THRESHOLDS},
                logk_rmse_prior_mean=float(np.sqrt(((c["log_k_eff"] - cfg.log_k_mean - np.log(c["sr"]) * c["smear"]) ** 2).mean())),
                logk_rmse_post_mean=float(np.sqrt(((c["log_k_eff"] - lk_p.mean(0).numpy()) ** 2).mean())),
                accept_rate=float(np.mean(acc_h[a.burn:])), mcmc_seconds=t_mcmc, n_forward_evals=a.iters * C,
                surrogate_ms_per_eval=1e3 * t_mcmc / (a.iters * C), sig_s_used=sig_s, sig_u_used=sig_u)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nl.npz")
    ap.add_argument("--model", default="runs/nl_mono2d/model.pt")
    ap.add_argument("--cases", default="0-9")
    ap.add_argument("--t_obs", type=float, default=120.0)
    ap.add_argument("--t_decide", type=float, default=180.0)
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--burn", type=int, default=500)
    ap.add_argument("--model_err", action="store_true")
    ap.add_argument("--err_cases", default="100-199")
    ap.add_argument("--out", default="runs/inverse_nl")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cfg = Config(); kl = KLField(cfg); d = np.load(a.data); predict = load_nl(a.model)
    merr = model_error(cfg, kl, d, predict, parse_range(a.err_cases), a.t_obs) if a.model_err else None
    # one solver timing for the cost comparison
    c0 = site(cfg, kl, d, 0); t0 = time.time()
    solve_nl(cfg, dict(log_k_eff=c0["log_k_eff"], drain=c0["drain"], q=c0["q"], Cc=c0["Cc"]))
    t_solver = time.time() - t0
    rows = []
    for ck in parse_range(a.cases):
        r = run(cfg, kl, d, ck, predict, a, merr); r["solver_ms_per_eval"] = 1e3 * t_solver
        r["equivalent_solver_hours"] = r["n_forward_evals"] * t_solver / 3600; rows.append(r)
        json.dump(r, open(f"{a.out}/site_{ck:03d}.json", "w"), indent=1)
        print(f"site {ck}: Cc true {r['Cc_true']:.2f} post {np.round(r['Cc_post'], 2)} | settle true {r['settle_final_true_mm']:.0f} "
              f"post {np.round(r['settle_final_post_mm'])} ({r['mcmc_seconds']:.0f}s)", flush=True)
    cov = lambda key, lo, hi, tru: float(np.mean([r[key][lo] <= r[tru] <= r[key][hi] for r in rows]))
    summ = dict(n_sites=len(rows), model_err=merr, args=vars(a),
                cover90_Cc=cov("Cc_post", 0, 2, "Cc_true"), cover90_settle=cov("settle_final_post_mm", 0, 2, "settle_final_true_mm"),
                cover50_settle=float(np.mean([r["settle_final_post_q25_75"][0] <= r["settle_final_true_mm"] <= r["settle_final_post_q25_75"][1] for r in rows])),
                cover90_ru=cov("ru_post_pct", 0, 4, "ru_true"),
                Cc_median_abs_err=float(np.mean([abs(r["Cc_post"][1] - r["Cc_true"]) for r in rows])),
                settle_median_abs_err_mm=float(np.mean([abs(r["settle_final_post_mm"][1] - r["settle_final_true_mm"]) for r in rows])),
                settle_prior_median_abs_err_mm=float(np.mean([abs(r["settle_final_prior_mm"][1] - r["settle_final_true_mm"]) for r in rows])),
                mean_width90_post_mm=float(np.mean([r["settle_final_post_mm"][2] - r["settle_final_post_mm"][0] for r in rows])),
                mean_width90_prior_mm=float(np.mean([r["settle_final_prior_mm"][2] - r["settle_final_prior_mm"][0] for r in rows])),
                accept_rate=float(np.mean([r["accept_rate"] for r in rows])),
                mcmc_seconds_mean=float(np.mean([r["mcmc_seconds"] for r in rows])),
                solver_ms_per_eval=1e3 * t_solver)
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
