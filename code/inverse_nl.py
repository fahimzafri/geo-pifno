"""Bayesian back-analysis for the NONLINEAR large-strain problem with the monotone operator.

Unknowns: KL coefficients xi of ln k0 AND the compression index Cc. Cc = lo + (hi - lo) * Phi(eta) with
eta ~ N(0, 1), so the prior on Cc is uniform on the training range and the joint prior on (xi, eta) is
standard normal. Sampled with preconditioned HMC (default) or pCN. Synthetic monitoring = nonlinear solver output stored in the test
set (settlement plates from large-strain kinematics, piezometers), plus noise.

python inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --cases 0-9 --out runs/inverse_nl
"""
import argparse, glob, json, os, time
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


def load_nl(path, device="cpu"):
    """Returns predict(lk, drain, q, Cc): inputs are moved to `device`; the output stays there."""
    cfg = Config(); ck = torch.load(path, map_location="cpu"); dev = torch.device(device)
    m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck["backbone"], n_extra=1)
    m.load_state_dict(ck["model"]); m.eval(); m.to(dev)
    st = ck["stats"]
    return lambda lk, dr, q, cc: m((lk.to(dev) - st["mu"]) / st["sd"], dr.to(dev), q.to(dev), ((cc.to(dev) - CC_MID) / CC_HALF)[:, None])


def settle_batch(cfg, u, q, Cc, P=NLParams):
    """Large-strain settlement (mm), vectorised over the batch. u (B, nt, nz, nx), q (nt,), Cc (B,)."""
    z = (torch.arange(cfg.nz, dtype=torch.float32, device=u.device) + 0.5) * cfg.dz
    q = q.to(u.device)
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
            s = settle_batch(cfg, u, torch.tensor(c["q"]), torch.tensor([c["Cc"]], dtype=torch.float32, device=u.device))[0].cpu().numpy()
            u = u.cpu()
        es.append((s - c["s"])[np.ix_(it_obs, plates)].ravel()); eu.append((u[0].numpy() - c["u"])[it_obs][:, pr, pc].ravel())
    es, eu = np.concatenate(es), np.concatenate(eu)
    return dict(sig_model_s=float(np.sqrt((es ** 2).mean())), sig_model_u=float(np.sqrt((eu ** 2).mean())),
                bias_s=float(es.mean()), bias_u=float(eu.mean()), n_cases=len(cases))


def run(cfg, kl, d, ck, predict, a, merr, seed=321, ckpt=None):
    rng = np.random.default_rng(seed + ck); torch.manual_seed(seed + ck)
    c = site(cfg, kl, d, ck); q = c["q"]
    it_obs = np.nonzero(cfg.times <= a.t_obs)[0]
    plates, centre, pr, pc = sensors(cfg, c["drain"])
    obs_s = c["s"][np.ix_(it_obs, plates)] + SIG_S * rng.standard_normal((len(it_obs), len(plates)))
    obs_u = c["u"][it_obs][:, pr, pc] + SIG_U * rng.standard_normal((len(it_obs), 3))
    sig_s, sig_u = SIG_S, SIG_U
    if merr:
        sig_s = float(np.hypot(SIG_S, merr["sig_model_s"])); sig_u = float(np.hypot(SIG_U, merr["sig_model_u"]))
    dev = torch.device(getattr(a, "device", "cpu"))       # surrogate device; the sampler state stays float64 on the CPU
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32, device=dev)
    smear_t = torch.tensor(c["smear"], dtype=torch.float32, device=dev); drain_t = torch.tensor(c["drain"], device=dev)
    q_t = torch.tensor(q, dtype=torch.float32, device=dev)
    os_t, ou_t = torch.tensor(obs_s, dtype=torch.float32, device=dev), torch.tensor(obs_u, dtype=torch.float32, device=dev)
    nk = cfg.n_kl

    def forward_g(z):                                      # differentiable forward map (used for the mode and HMC)
        z = z.to(dev); C = z.shape[0]; xi, eta = z[:, :nk], z[:, nk]
        lk = cfg.log_k_mean + cfg.log_k_std * (xi @ phi.T).reshape(C, cfg.nz, cfg.nx) + np.log(c["sr"]) * smear_t
        Cc = cc_of(eta)
        u = predict(lk, drain_t.expand(C, -1, -1), q_t.expand(C, -1), Cc)
        return u, settle_batch(cfg, u, q_t, Cc), lk, Cc
    _fwd = torch.no_grad()(forward_g)

    def forward(z):                                        # no-grad forward map, results on the CPU
        return tuple(t.cpu() for t in _fwd(z))

    def resid(z, fwd=forward_g):                           # scaled residual vector (C, n_obs)
        u, s, _, _ = fwd(z)
        rs = (s[:, it_obs][:, :, plates] - os_t) / sig_s
        ru = (u[:, it_obs][:, :, pr, pc] - ou_t) / sig_u
        return torch.cat([rs.flatten(1), ru.flatten(1)], 1)

    def nll(z):
        return 0.5 * (resid(z, _fwd) ** 2).sum(1).cpu()

    C = a.chains; D = nk + 1; t0 = time.time(); diag = {}
    if a.sampler == "pcn":                                 # original sampler, kept for reference
        z = torch.randn(C, D); cur = nll(z)
        beta = torch.full((C,), 0.2); acc_h, samples = [], []
        for it in range(a.iters):
            prop = torch.sqrt(1 - beta[:, None] ** 2) * z + beta[:, None] * torch.randn(C, D)
            pp = nll(prop); acc = torch.rand(C).log() < (cur - pp)
            z[acc] = prop[acc]; cur[acc] = pp[acc]; acc_h.append(acc.float().mean().item())
            if it < a.burn:
                beta = torch.clamp(beta * torch.exp(0.05 * (acc.float() - 0.25)), 0.01, 1.0)
            elif it % 10 == 0:
                samples.append(z.clone())
        chains = torch.stack(samples); n_eval = a.iters * C
    else:                                                  # preconditioned HMC, as in the linear calibration
        from mcmc import precond_hmc, save_atomic
        map_ck = f"{ckpt}.map.pt" if ckpt else None
        if map_ck and os.path.exists(map_ck):
            M = torch.load(map_ck, weights_only=False); m_map, J, Lc, z0, map_s = M["m_map"], M["J"], M["Lc"], M["z0"], M["map_seconds"]
            print(f"  site {ck}: loaded mode search from {map_ck}", flush=True)
        else:
            x = torch.randn(C, D).to(dev).requires_grad_(True); opt = torch.optim.Adam([x], lr=0.05)
            for _ in range(a.map_steps):
                obj = 0.5 * (resid(x) ** 2).sum(1) + 0.5 * (x ** 2).sum(1)
                opt.zero_grad(); obj.sum().backward(); opt.step()
            with torch.no_grad():
                obj = 0.5 * (resid(x, _fwd) ** 2).sum(1) + 0.5 * (x ** 2).sum(1)
            xm = x[obj.argmin()].detach().clone()[None].requires_grad_(True)
            lb = torch.optim.LBFGS([xm], lr=1, max_iter=200, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

            def closure():
                lb.zero_grad(); o = 0.5 * (resid(xm) ** 2).sum() + 0.5 * (xm ** 2).sum(); o.backward(); return o
            lb.step(closure)
            m_map = xm.detach()[0].cpu().clone()
            J = torch.autograd.functional.jacobian(lambda v: resid(v[None])[0].cpu(), m_map).double()
            Hm = J.T @ J + torch.eye(D, dtype=torch.float64); Hm = 0.5 * (Hm + Hm.T)
            Lh = torch.linalg.cholesky(Hm)
            Lc = torch.linalg.solve_triangular(Lh, torch.eye(D, dtype=torch.float64), upper=False).T   # Sigma = Lc Lc^T
            z0 = m_map.double() + torch.randn(C, D, dtype=torch.float64) @ Lc.T
            map_s = time.time() - t0
            if map_ck:
                save_atomic(dict(m_map=m_map, J=J, Lc=Lc, z0=z0, map_seconds=map_s), map_ck)

        def nll_grad(x):
            xf = x.float().detach().requires_grad_(True)
            ph = 0.5 * (resid(xf) ** 2).sum(1).cpu()
            gr, = torch.autograd.grad(ph.sum(), xf)
            return ph.detach().double(), gr.double()
        out = precond_hmc(nll_grad, z0, Lc, a.iters, a.burn, n_leap=a.n_leap, thin=a.thin, seed=seed + ck,
                          ckpt_path=(f"{ckpt}.chain.pt" if ckpt else None), ckpt_every=a.ckpt_every)
        chains = out["chains"].float(); acc_h = [out["acc"]] * (a.iters + 1); n_eval = out["n_grad"] * C
        diag.update(sampler="hmc", n_leap=a.n_leap, acc=out["acc"], eps_median=float(out["eps"].median()),
                    resumed_at=out["resumed_at"], map_seconds=map_s, n_grad_per_chain=out["n_grad"],
                    JtJ_n_eig_gt1=int((torch.linalg.eigvalsh(J.T @ J) > 1).sum()))
        t0 = time.time() - out["elapsed"] - map_s
    t_mcmc = time.time() - t0
    post = chains.reshape(-1, D)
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
    from mcmc import rhat_ess
    nd = chains.shape[0]
    dz = [rhat_ess(chains[:, :, j].numpy()) for j in range(D)]
    extra = [rhat_ess(sf.reshape(nd, C)), rhat_ess(ru_post.reshape(nd, C)), rhat_ess(Cc_p.numpy().reshape(nd, C))]
    diag.update(sampler=diag.get("sampler", a.sampler), chains=C, iters=a.iters, burn=a.burn, thin=a.thin,
                rhat_max=float(max(v[0] for v in dz + extra)), ess_min=float(min(v[1] for v in dz + extra)),
                rhat_settle=extra[0][0], ess_settle=extra[0][1], rhat_ru=extra[1][0], ess_ru=extra[1][1],
                rhat_Cc=extra[2][0], ess_Cc=extra[2][1])
    return dict(mcmc=diag, case=ck, Cc_true=c["Cc"], Cc_post=[float(v) for v in np.percentile(Cc_p.numpy(), [5, 50, 95])],
                settle_final_true_mm=float(c["s"][-1, centre]),
                settle_final_prior_mm=[float(v) for v in np.percentile(sf_pr, [5, 50, 95])],
                settle_final_post_mm=[float(v) for v in np.percentile(sf, [5, 50, 95])],
                settle_final_post_q25_75=[float(v) for v in np.percentile(sf, [25, 75])],
                ru_true=ru_true, ru_post_pct=[float(v) for v in np.percentile(ru_post, [5, 25, 50, 75, 95])],
                P_safe_post_by_thr={str(t): float((ru_post < t).mean()) for t in RU_THRESHOLDS},
                logk_rmse_prior_mean=float(np.sqrt(((c["log_k_eff"] - cfg.log_k_mean - np.log(c["sr"]) * c["smear"]) ** 2).mean())),
                logk_rmse_post_mean=float(np.sqrt(((c["log_k_eff"] - lk_p.mean(0).numpy()) ** 2).mean())),
                accept_rate=float(np.mean(acc_h[a.burn:])), mcmc_seconds=t_mcmc, n_forward_evals=n_eval,
                surrogate_ms_per_eval=1e3 * t_mcmc / n_eval, sig_s_used=sig_s, sig_u_used=sig_u,
                t_obs=a.t_obs, t_decide=a.t_decide), chains


def claim(path):
    """Claim a site for this process (parallel workers share one output folder). A claim whose process has gone is taken over."""
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
        except FileExistsError:
            try:
                pid = int(open(path).read().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid == os.getpid():
                return True
            try:
                if pid > 0:
                    os.kill(pid, 0); return False            # owner still running
            except PermissionError:
                return False                                 # exists, owned by another user
            except ProcessLookupError:
                pass
            if True:                                         # stale claim (owner gone or unreadable)
                try:
                    os.remove(path)                          # stale claim: owner gone
                except FileNotFoundError:
                    pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/nl.npz")
    ap.add_argument("--model", default="runs/nl_mono2d/model.pt")
    ap.add_argument("--cases", default="0-9")
    ap.add_argument("--t_obs", type=float, default=120.0)
    ap.add_argument("--t_decide", type=float, default=180.0)
    ap.add_argument("--sampler", choices=["hmc", "pcn"], default="hmc")
    ap.add_argument("--chains", type=int, default=32)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--burn", type=int, default=500)
    ap.add_argument("--thin", type=int, default=5)
    ap.add_argument("--n_leap", type=int, default=8)
    ap.add_argument("--map_steps", type=int, default=200)
    ap.add_argument("--ckpt_every", type=float, default=60.0)
    ap.add_argument("--rerun_rhat", type=float, default=1.05, help="rerun a site with --rerun_iters if R-hat > this or ESS < 200")
    ap.add_argument("--rerun_iters", type=int, default=3000)
    ap.add_argument("--rerun_burn", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="device for the surrogate (cpu | mps)")
    ap.add_argument("--no_summary", action="store_true", help="skip summary.json (parallel workers on a subset of sites)")
    ap.add_argument("--model_err", action="store_true")
    ap.add_argument("--err_cases", default="100-199")
    ap.add_argument("--out", default="runs/inverse_nl")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    cfg = Config(); kl = KLField(cfg); d = np.load(a.data); predict = load_nl(a.model, a.device)
    merr = model_error(cfg, kl, d, predict, parse_range(a.err_cases), a.t_obs) if a.model_err else None
    # one solver timing for the cost comparison
    c0 = site(cfg, kl, d, 0); t0 = time.time()
    solve_nl(cfg, dict(log_k_eff=c0["log_k_eff"], drain=c0["drain"], q=c0["q"], Cc=c0["Cc"]))
    t_solver = time.time() - t0
    from inverse import dump_json, summarise
    os.makedirs(f"{a.out}/ckpt", exist_ok=True)
    ok = lambda r: r["mcmc"].get("rhat_max", 9) <= a.rerun_rhat and r["mcmc"].get("ess_min", 0) >= 200
    rows = []
    for ck in parse_range(a.cases):
        fp = f"{a.out}/site_{ck:03d}.json"
        if os.path.exists(fp):
            r = json.load(open(fp))
            if (r.get("mcmc") or {}).get("sampler") == a.sampler:
                rows.append(r); print(f"site {ck}: loaded from {fp}", flush=True); continue
        if not claim(f"{a.out}/ckpt/site_{ck:03d}.claim"):
            print(f"site {ck}: claimed by another worker, skipped", flush=True); continue
        r, ch = run(cfg, kl, d, ck, predict, a, merr, ckpt=f"{a.out}/ckpt/site_{ck:03d}_it{a.iters}")
        if a.sampler != "pcn" and not ok(r):
            dump_json(r, f"{a.out}/site_{ck:03d}_short.json")
            print(f"site {ck}: R-hat {r['mcmc']['rhat_max']:.3f} ESS {r['mcmc']['ess_min']:.0f}; rerun with {a.rerun_iters} it", flush=True)
            a2 = argparse.Namespace(**vars(a)); a2.iters, a2.burn = a.rerun_iters, a.rerun_burn
            r, ch = run(cfg, kl, d, ck, predict, a2, merr, ckpt=f"{a.out}/ckpt/site_{ck:03d}_it{a.rerun_iters}")
            r["rerun"] = True
        r["solver_ms_per_eval"] = 1e3 * t_solver; r["equivalent_solver_hours"] = r["n_forward_evals"] * t_solver / 3600
        np.savez_compressed(f"{a.out}/site_{ck:03d}_chains.npz", z=ch.numpy())
        dump_json(r, fp); rows.append(r)
        for f_ in glob.glob(f"{a.out}/ckpt/site_{ck:03d}_*"):
            os.remove(f_)
        if os.path.exists(f"{a.out}/ckpt/site_{ck:03d}.claim"):
            os.remove(f"{a.out}/ckpt/site_{ck:03d}.claim")
        print(f"site {ck}: Cc true {r['Cc_true']:.2f} post {np.round(r['Cc_post'], 2)} | settle true {r['settle_final_true_mm']:.0f} "
              f"post {np.round(r['settle_final_post_mm'])} | Rhat {r['mcmc']['rhat_max']:.3f} ESS {r['mcmc']['ess_min']:.0f} "
              f"({r['mcmc_seconds']:.0f}s)", flush=True)
    if a.no_summary:
        return
    if len(rows) < len(parse_range(a.cases)):
        print(f"summary not written: {len(rows)} of {len(parse_range(a.cases))} sites finished", flush=True); return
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
    for r in rows:                                         # keys expected by inverse.summarise
        r.setdefault("P_safe_prior", None)
    summ["calibration"] = summarise(rows)
    summ["n_converged"] = int(sum(ok(r) for r in rows)) if a.sampler != "pcn" else None
    summ["unconverged"] = [r["case"] for r in rows if a.sampler != "pcn" and not ok(r)]
    dump_json(summ, f"{a.out}/summary.json"); print(json.dumps({k: v for k, v in summ.items() if k != "args"}, indent=1, default=str))


if __name__ == "__main__":
    main()
