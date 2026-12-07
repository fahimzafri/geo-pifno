"""Digital-twin step: Bayesian back-analysis of the permeability field from monitoring data.

The trained operator is the forward model inside preconditioned Crank-Nicolson (pCN) MCMC over
the Karhunen-Loeve coefficients xi of ln k. pCN is well defined in function space, so its
acceptance rate does not collapse as the number of KL modes grows.

Synthetic "field" data come from the reference solver (not the network), so the posterior also
absorbs surrogate error. Outputs: posterior k field, forecast settlement with credible band, and
P(next stage is safe) = P(mean excess pore pressure ratio u/q < threshold at the decision time).

Single case (with figures):
    python inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --case 0 --out runs/inverse_case0
Calibration over many synthetic sites (no figures, one JSON per site + summary):
    python inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --out runs/calib
    add --model_err to inflate the likelihood variance by the surrogate error, estimated on
    test cases --err_cases (default 100-199, disjoint from the calibration sites).
"""
import argparse, glob, time, json, os
import numpy as np
import torch
from config import Config
from fields import KLField, drain_layout
from fno3d import load_surrogate
from solver import solve, settlement

SIG_S, SIG_U = 5.0, 2.0             # measurement noise: settlement plates (mm), piezometers (kPa)
RU_THRESHOLDS = (0.1, 0.2, 0.3)     # fixed before any calibration run (see RESULTS_LOG.md)


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def sensors(cfg, drain):
    """Settlement plates at fixed fractions of the width; piezometers at mid-depth, between drains."""
    plates = np.round(np.array([1, 2.5, 4, 5.5, 7]) / 8 * cfg.nx).astype(int)
    centre = cfg.nx // 2
    nondrain_cols = np.nonzero(~drain.any(0))[0]
    target = np.round(np.array([0.25, 0.5, 0.75]) * cfg.nx)
    piezo_cols = nondrain_cols[np.argmin(np.abs(nondrain_cols[:, None] - target), 0)]
    piezo_rows = np.array([cfg.nz // 2] * 3)
    return plates, centre, piezo_rows, piezo_cols


def site(cfg, kl, d, ck):
    xi_true = d["test_xi"][ck]; q = d["test_q"][ck]
    drain, smear = drain_layout(cfg, d["test_spacing"][ck], d["test_depth_frac"][ck])
    sr = d["test_smear_ratio"][ck]
    return dict(log_k_eff=kl.log_k(xi_true) + np.log(sr) * smear, drain=drain, q=q), smear, sr


def estimate_model_error(cfg, kl, d, predict, cases, t_obs):
    """Std of surrogate - solver at the monitored quantities, over held-out test cases."""
    it_obs = np.nonzero(cfg.times <= t_obs)[0]
    es, eu = [], []
    for ck in cases:
        case, _, _ = site(cfg, kl, d, ck)
        plates, _, pr, pc = sensors(cfg, case["drain"])
        u_true = d["test_u"][ck].astype(np.float64)
        with torch.no_grad():
            u = predict(torch.tensor(case["log_k_eff"], dtype=torch.float32)[None],
                        torch.tensor(case["drain"])[None], torch.tensor(case["q"], dtype=torch.float32)[None])[0].cpu().numpy()
        s_hat = settlement(cfg, u, case["q"]); s_true = settlement(cfg, u_true, case["q"])
        es.append((s_hat - s_true)[np.ix_(it_obs, plates)].ravel())
        eu.append((u - u_true)[it_obs][:, pr, pc].ravel())
    es, eu = np.concatenate(es), np.concatenate(eu)
    return dict(sig_model_s=float(np.sqrt((es ** 2).mean())), sig_model_u=float(np.sqrt((eu ** 2).mean())),
                bias_s=float(es.mean()), bias_u=float(eu.mean()), n_cases=len(cases))


def _solve_one(args):
    lk, dr, q = args
    return solve(Config(), dict(log_k_eff=lk.astype(np.float64), drain=dr, q=q.astype(np.float64))).astype(np.float32)


def solver_predict(procs=8):
    """Reference forward model for the MCMC: the finite-volume solver itself (one process per chain)."""
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(procs)

    def predict(lk, dr, q):
        jobs = [(lk[b].numpy(), dr[b].numpy(), q[b].numpy()) for b in range(lk.shape[0])]
        return torch.from_numpy(np.stack(pool.map(_solve_one, jobs, chunksize=1)))
    return predict


def _rank_normal(x):
    from scipy.stats import norm, rankdata
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))


def rhat_ess(x):
    """Rank-normalised split-R-hat and bulk ESS (Vehtari et al. 2021) of draws x: (n_draws, n_chains)."""
    n = x.shape[0] // 2
    y = _rank_normal(np.concatenate([x[:n], x[n:2 * n]], 1))          # split chains: (n, 2C)
    m = y.shape[1]; cm = y.mean(0); W = y.var(0, ddof=1).mean(); B = n * cm.var(ddof=1)
    var_plus = (n - 1) / n * W + B / n
    rhat = float(np.sqrt(var_plus / W)) if W > 0 else float("nan")
    # ESS with Geyer's initial monotone sequence on the multi-chain autocorrelation
    yc = y - cm
    f = np.fft.rfft(yc, 2 * n, axis=0); acov = np.fft.irfft(f * np.conj(f), axis=0)[:n] / n
    rho = 1 - (W - acov.mean(1)) / var_plus
    rho[0] = 1.0
    t, s_prev, k = 0.0, np.inf, 0
    while k + 1 < n:
        p = rho[k] + rho[k + 1]
        if p < 0:
            break
        p = min(p, s_prev); t += p; s_prev = p; k += 2
    tau = -1 + 2 * t
    return rhat, float(m * n / max(tau, 1e-12))


def targeted_design(cfg, kl, d, cases, lead=30.0, t_obs_min=30.0, ru_lim=0.3, half_width=0.15, seed=2024):
    """Decision-time design for the calibration study (fixed before any MCMC run, saved to design.json).

    Site i gets a target true r_u drawn uniformly just below (even i: [lim - hw, lim]) or just above
    (odd i: [lim, lim + hw]) the limit, so about half the sites are truly unsafe. The decision day is the grid time
    (>= t_obs_min + lead) at which the reference-solver r_u is closest to the target; monitoring stops `lead` days
    earlier, so every forecast has the same horizon. Only the design uses the reference solution; the back-analysis
    sees monitoring data up to t_obs only."""
    rng = np.random.default_rng(seed); out = {}
    for i, ck in enumerate(cases):
        lo, hi = (ru_lim - half_width, ru_lim) if i % 2 == 0 else (ru_lim, ru_lim + half_width)
        target = float(rng.uniform(lo, hi))
        case, _, _ = site(cfg, kl, d, ck)
        _, _, pr, pc = sensors(cfg, case["drain"])
        ru = d["test_u"][ck][:, pr, pc].mean(1) / np.maximum(case["q"], 1e-6)
        ok = np.nonzero(cfg.times >= t_obs_min + lead)[0]
        it = int(ok[np.argmin(np.abs(ru[ok] - target))])
        out[int(ck)] = dict(ru_target=target, t_decide=float(cfg.times[it]), t_obs=float(cfg.times[it] - lead),
                            ru_true_design=float(ru[it]))
    return out


def dump_json(obj, path):
    """Write JSON via a temp file + rename, so a crash never leaves a half-written file."""
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def back_analyse(cfg, kl, d, ck, predict, a, model_err=None, seed=123, precond_predict=None):
    """Run pCN MCMC for test case ck. Returns (results dict, arrays for plotting)."""
    rng = np.random.default_rng(seed + ck); torch.manual_seed(seed + ck)
    case, smear, sr = site(cfg, kl, d, ck)
    q = case["q"]; drain = case["drain"]
    t0 = time.time(); u_true = solve(cfg, case); t_solver = time.time() - t0
    s_true = settlement(cfg, u_true, q)
    it_obs = np.nonzero(cfg.times <= a.t_obs)[0]
    plates, centre, piezo_rows, piezo_cols = sensors(cfg, drain)
    obs_s = s_true[np.ix_(it_obs, plates)] + SIG_S * rng.standard_normal((len(it_obs), len(plates)))
    obs_u = u_true[it_obs][:, piezo_rows, piezo_cols] + SIG_U * rng.standard_normal((len(it_obs), 3))
    sig_s, sig_u = SIG_S, SIG_U
    if model_err:
        sig_s = float(np.hypot(SIG_S, model_err["sig_model_s"])); sig_u = float(np.hypot(SIG_U, model_err["sig_model_u"]))

    dev = torch.device(getattr(a, "device", "cpu") if a.model != "solver" else "cpu")
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32).to(dev)
    smear_t = torch.tensor(smear, dtype=torch.float32).to(dev); drain_t = torch.tensor(drain).to(dev)
    q_t = torch.tensor(q, dtype=torch.float32).to(dev)
    obs_s_t = torch.tensor(obs_s, dtype=torch.float32).to(dev); obs_u_t = torch.tensor(obs_u, dtype=torch.float32).to(dev)

    def make_forward(pred):                                # computed on `dev`; pred must return tensors on `dev`
        def fwd(xi):                                       # xi: (C, n_kl)
            C = xi.shape[0]; xi = xi.to(dev)
            lk = cfg.log_k_mean + cfg.log_k_std * (xi @ phi.T).reshape(C, cfg.nz, cfg.nx)
            lk = lk + np.log(sr) * smear_t
            u = pred(lk, drain_t.expand(C, -1, -1), q_t.expand(C, -1)).to(dev)
            s = 1000 * cfg.mv * (q_t[None, :, None, None] - u).sum(2) * cfg.dz
            return u, s, lk
        return fwd

    def make_resid(fwd):
        def resid(xi):                                     # scaled residual vector (C, n_obs), returned on the CPU
            u, s, _ = fwd(xi)
            rs = (s[:, it_obs][:, :, plates] - obs_s_t) / sig_s
            ru = (u[:, it_obs][:, :, piezo_rows, piezo_cols] - obs_u_t) / sig_u
            return torch.cat([rs.flatten(1), ru.flatten(1)], 1).cpu()
        return resid

    _fwd_ng = torch.no_grad()(make_forward(predict))
    forward = lambda xi: tuple(t.cpu() for t in _fwd_ng(xi))
    resid = make_resid(_fwd_ng)

    def neg_log_lik(xi):
        return 0.5 * (resid(xi) ** 2).sum(1)

    C = a.chains
    t0 = time.time()
    m_map, Lc, Hm = None, None, None
    ck_base = getattr(a, "ckpt", None) if a.sampler in ("blocked", "mala", "hmc") else None
    map_ck = f"{ck_base}.map.pt" if ck_base else None
    if map_ck and os.path.exists(map_ck):                  # resume: reuse the saved mode, Jacobian and chain starts
        M = torch.load(map_ck, weights_only=False)
        m_map, J, Hm, Lc, ev, xi = M["m_map"], M["J"], M["Hm"], M["Lc"], M["ev"], M["xi"]
        map_obj, map_obj_adam, map_seconds = M["map_obj"], M["map_obj_adam"], M["map_seconds"]
        print(f"  site {ck}: loaded mode search from {map_ck}", flush=True)
    elif a.sampler in ("gpcn", "blocked", "mala", "hmc"):
        # Laplace (Gauss-Newton) approximation at the posterior mode, from the differentiable surrogate (or the
        # preconditioning surrogate when the target is the solver). It only shapes the proposal; the MH step keeps
        # the target exact (generalized pCN, Rudolf & Sprungk 2018).
        pre_fwd = make_forward(precond_predict or predict); pre_res = make_resid(pre_fwd)
        x = torch.randn(C, cfg.n_kl).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.05)
        for _ in range(a.map_steps):
            obj = 0.5 * (pre_res(x) ** 2).sum(1) + 0.5 * (x ** 2).sum(1)
            opt.zero_grad(); obj.sum().backward(); opt.step()
        with torch.no_grad():
            obj = 0.5 * (pre_res(x) ** 2).sum(1) + 0.5 * (x ** 2).sum(1)
        map_obj_adam = [float(v) for v in obj]
        xm = x[obj.argmin()].detach().clone()[None].requires_grad_(True)     # L-BFGS polish of the best start
        lb = torch.optim.LBFGS([xm], lr=1, max_iter=200, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(); o = 0.5 * (pre_res(xm) ** 2).sum() + 0.5 * (xm ** 2).sum(); o.backward(); return o
        lb.step(closure)
        m_map = xm.detach()[0].clone()
        J = torch.autograd.functional.jacobian(lambda v: pre_res(v[None])[0], m_map).double()   # exact (n_obs, n_kl)
        Hm = J.T @ J + torch.eye(cfg.n_kl, dtype=torch.float64); Hm = 0.5 * (Hm + Hm.T)
        Lh = torch.linalg.cholesky(Hm)                                        # H = Lh Lh^T, Sigma = Lh^-T Lh^-1
        Lc = torch.linalg.solve_triangular(Lh, torch.eye(cfg.n_kl, dtype=torch.float64), upper=False).T  # Sigma = Lc Lc^T
        ev = torch.linalg.eigvalsh(J.T @ J)
        with torch.no_grad():
            map_obj = float(0.5 * (pre_res(m_map[None]) ** 2).sum() + 0.5 * (m_map ** 2).sum())
        m_map = m_map.double(); Hm = Hm; Lc = Lc
        xi = (m_map + a.start_scale * torch.randn(C, cfg.n_kl, dtype=torch.float64) @ Lc.T).float()
        if a.map_only:
            return dict(case=ck, m_map=m_map.numpy(), J=J.numpy(), map_obj=map_obj), None
        map_seconds = time.time() - t0
        if map_ck:
            from mcmc import save_atomic
            save_atomic(dict(m_map=m_map, J=J, Hm=Hm, Lc=Lc, ev=ev, xi=xi, map_obj=map_obj, map_obj_adam=map_obj_adam,
                             map_seconds=map_seconds), map_ck)
    else:
        xi = torch.randn(C, cfg.n_kl); map_seconds = 0.0; map_obj = None; map_obj_adam = []; ev = torch.zeros(1)

    def log_ref(x):                                        # log N(x; m, Sigma) up to a constant, Sigma^-1 = H
        dx = x.double() - m_map
        return (-0.5 * ((dx @ Hm) * dx).sum(1)).float()

    def log_target(x, ph):                                 # log prior + log lik
        return -ph - 0.5 * (x ** 2).sum(1)

    blk = None
    if a.sampler == "blocked":
        from mcmc import blocked_pcn, informed_basis
        Vr, Vc, _ = informed_basis(J.numpy(), eig_min=a.eig_min)
        t0 = time.time()
        blk = blocked_pcn(neg_log_lik, xi, Vr, Vc, a.iters, a.burn, thin=a.thin, seed=seed + ck,
                          ckpt_path=(f"{ck_base}.chain.pt" if ck_base else None), ckpt_every=getattr(a, "ckpt_every", 60.0))
        samples, phi_trace = list(blk["chains"]), list(blk["phi"])
        acc_hist = [blk["acc_r"]] * (a.iters + 1); beta = blk["beta_c"]
    hmc = None
    if a.sampler in ("mala", "hmc"):
        from mcmc import precond_hmc
        _res_g = make_resid(make_forward(predict))

        def nll_grad(x):                                   # Phi and dPhi/dx through the differentiable surrogate
            xf = x.float().detach().requires_grad_(True)
            ph = 0.5 * (_res_g(xf) ** 2).sum(1)
            gr, = torch.autograd.grad(ph.sum(), xf)
            return ph.detach().double(), gr.double()
        t0 = time.time()
        hmc = precond_hmc(nll_grad, xi.double(), Lc, a.iters, a.burn, n_leap=(1 if a.sampler == "mala" else a.n_leap),
                          thin=a.thin, seed=seed + ck, ckpt_path=(f"{ck_base}.chain.pt" if ck_base else None),
                          ckpt_every=getattr(a, "ckpt_every", 60.0))
        blk = dict(elapsed=hmc["elapsed"], resumed_at=hmc["resumed_at"])
        samples, phi_trace = list(hmc["chains"]), list(hmc["phi"])
        acc_hist = [hmc["acc"]] * (a.iters + 1); beta = hmc["eps"]
    phi_cur = neg_log_lik(xi)
    if blk is None:
        beta = torch.full((C,), 0.2 if a.sampler == "pcn" else 0.5); acc_hist, samples, phi_trace = [], [], []
    warm, refit_at = [], (a.burn // 2 if (a.sampler == "gpcn" and a.refit) else -1)
    if blk is None:
        t0 = time.time()
    for it in range(a.iters if blk is None else 0):
        if it == refit_at:                                  # moment-matched reference Gaussian from pooled warm-up
            W = torch.cat(warm).double(); m_map = W.mean(0)  # draws, then frozen for the rest of the run
            Sig = torch.cov(W.T) + 1e-6 * torch.eye(cfg.n_kl, dtype=torch.float64)
            Hm = torch.linalg.inv(Sig); Hm = 0.5 * (Hm + Hm.T); Lc = torch.linalg.cholesky(Sig)
            beta = torch.full((C,), 0.5)
        if refit_at > 0 and refit_at // 2 <= it < refit_at:
            warm.append(xi.clone())
        z = torch.randn(C, cfg.n_kl)
        if a.sampler == "gpcn":
            bd = beta.double()[:, None]
            prop = (m_map + torch.sqrt(1 - bd ** 2) * (xi.double() - m_map) + bd * (z.double() @ Lc.T)).float()
            phi_prop = neg_log_lik(prop)
            log_a = (log_target(prop, phi_prop) - log_ref(prop)) - (log_target(xi, phi_cur) - log_ref(xi))
        else:
            prop = torch.sqrt(1 - beta[:, None] ** 2) * xi + beta[:, None] * z
            phi_prop = neg_log_lik(prop)
            log_a = phi_cur - phi_prop
        acc = torch.rand(C).log() < log_a
        xi[acc] = prop[acc]; phi_cur[acc] = phi_prop[acc]
        acc_hist.append(acc.float().mean().item())
        if it < a.burn:                                     # Robbins-Monro adaptation of the step size
            beta = torch.clamp(beta * torch.exp(0.05 * (acc.float() - a.target_acc)), 0.01, 1.0)
        elif (it - a.burn) % a.thin == 0:
            samples.append(xi.clone()); phi_trace.append(phi_cur.clone())
    t_mcmc = (blk["elapsed"] if blk is not None else time.time() - t0) + map_seconds   # includes the mode search and Jacobian
    chains = torch.stack(samples)                          # (n_draws, C, n_kl)
    post = chains.reshape(-1, cfg.n_kl)
    n_eval = (hmc["n_grad"] * C) if hmc else a.iters * C * (2 if blk is not None else 1)   # hmc: gradient evaluations

    def forward_chunked(xi, chunk=100):
        outs = [forward(xi[i:i + chunk]) for i in range(0, xi.shape[0], chunk)]
        return tuple(torch.cat([o[j] for o in outs]) for j in range(3))
    u_post, s_post, lk_post = forward_chunked(post)
    g = torch.Generator().manual_seed(seed)
    u_prior, s_prior, _ = forward_chunked(torch.randn(len(post), cfg.n_kl, generator=g))
    itd = int(np.argmin(np.abs(cfg.times - a.t_decide)))

    def ru(u):
        return (u[:, itd][:, piezo_rows, piezo_cols].mean(1) / max(q[itd], 1e-6)).numpy()
    ru_true = float(u_true[itd][piezo_rows, piezo_cols].mean() / max(q[itd], 1e-6))
    ru_post, ru_prior = ru(u_post), ru(u_prior)
    sf_post = s_post[:, -1, centre].numpy(); sf_prior = s_prior[:, -1, centre].numpy()
    nd = chains.shape[0]
    diag = {f"xi{j}": rhat_ess(chains[:, :, j].numpy()) for j in range(cfg.n_kl)}
    diag["settle_final"] = rhat_ess(sf_post.reshape(nd, C)); diag["ru_decide"] = rhat_ess(ru_post.reshape(nd, C))
    diag["phi"] = rhat_ess(torch.stack(phi_trace).numpy())
    xi_true_t = torch.tensor(d["test_xi"][ck], dtype=torch.float32)[None]
    _, _, lk_true = forward(xi_true_t)
    n_obs = obs_s.size + obs_u.size
    phi_true = float(neg_log_lik(xi_true_t)[0])
    phi_post = torch.stack(phi_trace).numpy()
    mcmc_diag = dict(
        rhat_max=float(max(v[0] for v in diag.values())), ess_min=float(min(v[1] for v in diag.values())),
        rhat_settle=diag["settle_final"][0], ess_settle=diag["settle_final"][1],
        rhat_ru=diag["ru_decide"][0], ess_ru=diag["ru_decide"][1],
        rhat_xi_max=float(max(diag[f"xi{j}"][0] for j in range(cfg.n_kl))),
        ess_xi_min=float(min(diag[f"xi{j}"][1] for j in range(cfg.n_kl))),
        n_draws_per_chain=nd, resumed_at=(blk.get("resumed_at") if blk else None), thin=a.thin, sampler=a.sampler, refit=bool(refit_at > 0),
        blocked=(dict(r=int(Vr.shape[1]), acc_r=blk["acc_r"], acc_c=blk["acc_c"]) if (blk and not hmc) else None),
        hmc=(dict(n_leap=(1 if a.sampler == "mala" else a.n_leap), acc=hmc["acc"], eps_median=float(hmc["eps"].median()),
                  n_grad_per_chain=hmc["n_grad"]) if hmc else None), map_seconds=map_seconds, map_obj=map_obj, map_obj_adam_starts=map_obj_adam,
        JtJ_eig_top5=[float(v) for v in ev.flip(0)[:5]], JtJ_n_eig_gt1=int((ev > 1).sum()), start_scale=a.start_scale, chains=C, iters=a.iters, burn=a.burn, beta_final=[float(b) for b in beta],
        n_obs=int(n_obs), phi_at_truth=phi_true, phi_post_median=float(np.median(phi_post)),
        phi_post_chain_medians=[float(v) for v in np.median(phi_post, 0)],
        logk_param_check_maxabs=float((lk_true[0].numpy() - case["log_k_eff"]).__abs__().max()))
    res = dict(mcmc=mcmc_diag, 
        case=ck, accept_rate=float(np.mean(acc_hist[a.burn:])), n_forward_evals=n_eval,
        mcmc_seconds=t_mcmc, surrogate_ms_per_eval=1e3 * t_mcmc / n_eval,
        solver_ms_per_eval=1e3 * t_solver, equivalent_solver_hours=n_eval * t_solver / 3600,
        sig_s_used=sig_s, sig_u_used=sig_u,
        logk_rmse_prior_mean=float(np.sqrt(((case["log_k_eff"] - cfg.log_k_mean - np.log(sr) * smear) ** 2).mean())),
        logk_rmse_post_mean=float(np.sqrt(((case["log_k_eff"] - lk_post.mean(0).numpy()) ** 2).mean())),
        settle_final_true_mm=float(s_true[-1, centre]),
        settle_final_prior_mm=[float(v) for v in np.percentile(sf_prior, [5, 50, 95])],
        settle_final_post_mm=[float(v) for v in np.percentile(sf_post, [5, 50, 95])],
        settle_final_post_q25_75=[float(v) for v in np.percentile(sf_post, [25, 75])],
        ru_true=ru_true,
        ru_post_pct=[float(v) for v in np.percentile(ru_post, [5, 25, 50, 75, 95])],
        P_safe_prior=float((ru_prior < a.ru_max).mean()),
        P_safe_post=float((ru_post < a.ru_max).mean()),
        P_safe_post_by_thr={str(t): float((ru_post < t).mean()) for t in RU_THRESHOLDS},
    )
    arrays = dict(chains=chains.numpy().astype(np.float32), phi_trace=phi_post.astype(np.float32),
                  beta=beta.numpy(), case=case, lk_post=lk_post, s_prior=s_prior, s_post=s_post, s_true=s_true,
                  it_obs=it_obs, obs_s=obs_s, centre=centre, plates=plates)
    return res, arrays


def plot(cfg, a, arrays, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    case, lk_post = arrays["case"], arrays["lk_post"]; c = arrays["centre"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
    ext = [0, cfg.width, cfg.depth, 0]
    vmin, vmax = case["log_k_eff"].min(), case["log_k_eff"].max()
    for a_, f, t in [(ax[0], case["log_k_eff"], "True ln k"), (ax[1], lk_post.mean(0).numpy(), "Posterior mean ln k"),
                     (ax[2], lk_post.std(0).numpy(), "Posterior std ln k")]:
        im = a_.imshow(f, extent=ext, aspect="auto", cmap="viridis",
                       **({} if "std" in t else dict(vmin=vmin, vmax=vmax)))
        a_.set_title(t); a_.set_xlabel("x (m)"); a_.set_ylabel("z (m)"); plt.colorbar(im, ax=a_)
    plt.tight_layout(); plt.savefig(f"{out}/posterior_field.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    t = cfg.times
    for S, col, lab in [(arrays["s_prior"][:, :, c].numpy(), "0.7", "Prior 90% band"),
                        (arrays["s_post"][:, :, c].numpy(), "C0", "Posterior 90% band")]:
        lo, md, hi = np.percentile(S, [5, 50, 95], axis=0)
        ax.fill_between(t, lo, hi, color=col, alpha=0.35, label=lab); ax.plot(t, md, color=col)
    ax.plot(t, arrays["s_true"][:, c], "k--", label="True (FV solver)")
    ip = int(np.nonzero(arrays["plates"] == c)[0][0])
    ax.plot(t[arrays["it_obs"]], arrays["obs_s"][:, ip], "r.", label="Observed plate")
    ax.axvline(a.t_obs, color="r", lw=0.8); ax.invert_yaxis()
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Settlement at centre (mm)"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{out}/settlement_forecast.png", dpi=150); plt.close()


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided binomial confidence interval for k successes in n trials."""
    from scipy.stats import beta
    if n == 0:
        return [None, None]
    return [float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0,
            float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0]


def summarise(rows):
    """Calibration over many sites: interval coverage and decision quality at fixed thresholds."""
    cov = lambda lo, hi, v: float(np.mean([l <= x <= h for l, h, x in zip(lo, hi, v)]))
    st = [r["settle_final_true_mm"] for r in rows]
    k90 = sum(r["settle_final_post_mm"][0] <= r["settle_final_true_mm"] <= r["settle_final_post_mm"][2] for r in rows)
    out = dict(n_sites=len(rows), cover90_settle_k=int(k90), cover90_settle_ci95=clopper_pearson(int(k90), len(rows)),
               cover90_settle=cov([r["settle_final_post_mm"][0] for r in rows], [r["settle_final_post_mm"][2] for r in rows], st),
               cover50_settle=cov([r["settle_final_post_q25_75"][0] for r in rows], [r["settle_final_post_q25_75"][1] for r in rows], st),
               cover90_ru=cov([r["ru_post_pct"][0] for r in rows], [r["ru_post_pct"][4] for r in rows], [r["ru_true"] for r in rows]),
               cover50_ru=cov([r["ru_post_pct"][1] for r in rows], [r["ru_post_pct"][3] for r in rows], [r["ru_true"] for r in rows]),
               settle_median_abs_err_mm=float(np.mean([abs(r["settle_final_post_mm"][1] - r["settle_final_true_mm"]) for r in rows])),
               settle_prior_median_abs_err_mm=float(np.mean([abs(r["settle_final_prior_mm"][1] - r["settle_final_true_mm"]) for r in rows])),
               mean_width90_post_mm=float(np.mean([r["settle_final_post_mm"][2] - r["settle_final_post_mm"][0] for r in rows])),
               mean_width90_prior_mm=float(np.mean([r["settle_final_prior_mm"][2] - r["settle_final_prior_mm"][0] for r in rows])),
               logk_rmse_prior=float(np.mean([r["logk_rmse_prior_mean"] for r in rows])),
               logk_rmse_post=float(np.mean([r["logk_rmse_post_mean"] for r in rows])),
               accept_rate=float(np.mean([r["accept_rate"] for r in rows])),
               mcmc_seconds_mean=float(np.mean([r["mcmc_seconds"] for r in rows])),
               decision={})
    for t in RU_THRESHOLDS:
        safe = np.array([r["ru_true"] < t for r in rows])
        say = np.array([r["P_safe_post_by_thr"][str(t)] > 0.95 for r in rows])
        out["decision"][str(t)] = dict(
            n_truly_safe=int(safe.sum()), n_truly_unsafe=int((~safe).sum()),
            accuracy=float((say == safe).mean()),
            false_safe=int((say & ~safe).sum()), false_unsafe=int((~say & safe).sum()),
            false_safe_rate=float((say & ~safe).sum() / max((~safe).sum(), 1)),
            false_unsafe_rate=float((~say & safe).sum() / max(safe.sum(), 1)),
            false_safe_rate_ci95=clopper_pearson(int((say & ~safe).sum()), int((~safe).sum())),
            false_unsafe_rate_ci95=clopper_pearson(int((~say & safe).sum()), int(safe.sum())),
            brier=float(np.mean([(r["P_safe_post_by_thr"][str(t)] - float(s)) ** 2 for r, s in zip(rows, safe)])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/consol.npz")
    ap.add_argument("--model", default="runs/st2d_full/model.pt")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--cases", default="", help="e.g. 0-49: calibration over many sites")
    ap.add_argument("--t_obs", type=float, default=120.0, help="days of monitoring available")
    ap.add_argument("--t_decide", type=float, default=180.0, help="day the next stage would be placed")
    ap.add_argument("--ru_max", type=float, default=0.3, help="allowable mean u/q at piezometers")
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--burn", type=int, default=500)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--sampler", choices=["pcn", "gpcn", "blocked", "mala", "hmc"], default="pcn",
                    help="pcn: prior-preconditioned; gpcn: Laplace-preconditioned (generalized) pCN")
    ap.add_argument("--map_steps", type=int, default=300)
    ap.add_argument("--n_leap", type=int, default=8, help="hmc: max leapfrog steps (jittered in [n/2, n])")
    ap.add_argument("--eig_min", type=float, default=1.0, help="blocked: J^T J eigenvalue threshold for the informed block")
    ap.add_argument("--start_scale", type=float, default=1.5, help="gpcn: chains start at m + start_scale * N(0, Sigma)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--map_only", action="store_true", help="gpcn: save mode and Jacobian (map_XXX.npz) and stop")
    ap.add_argument("--refit", type=int, default=1, help="gpcn: refit the reference Gaussian to pooled warm-up draws at burn/2")
    ap.add_argument("--device", default="cpu", help="device for the surrogate (cpu | mps)")
    ap.add_argument("--target_acc", type=float, default=0.25)
    ap.add_argument("--precond_model", default="runs/st2d_full/model.pt", help="surrogate used for the Laplace proposal when --model solver")
    ap.add_argument("--procs", type=int, default=8, help="--model solver: worker processes")
    ap.add_argument("--model_err", action="store_true", help="add surrogate error to the likelihood variance")
    ap.add_argument("--err_cases", default="100-199")
    ap.add_argument("--design", choices=["fixed", "targeted"], default="fixed",
                    help="fixed: same t_obs/t_decide at every site; targeted: per-site decision day with true r_u spread around --ru_max")
    ap.add_argument("--lead", type=float, default=30.0, help="targeted design: days between end of monitoring and decision")
    ap.add_argument("--design_cases", default="0-49", help="targeted design is drawn over these sites (then looked up)")
    ap.add_argument("--rerun_rhat", type=float, default=0.0,
                    help="multi-site: if max R-hat exceeds this, rerun the site with --rerun_iters (first run kept as site_XXX_short.json)")
    ap.add_argument("--rerun_iters", type=int, default=12000)
    ap.add_argument("--redo_iters", type=int, default=0,
                    help="final pass: rerun finished sites failing R-hat<=1.05/ESS>=200 at this length (old result kept as site_XXX_pre_redo.json)")
    ap.add_argument("--redo_burn", type=int, default=0)
    ap.add_argument("--ckpt_every", type=float, default=60.0, help="blocked sampler: seconds between state checkpoints")
    ap.add_argument("--rerun_burn", type=int, default=4000)
    ap.add_argument("--out", default="runs/inverse")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    cfg = Config(); kl = KLField(cfg); d = np.load(a.data)
    predict = solver_predict(a.procs) if a.model == "solver" else load_surrogate(a.model, a.device, keep_on_device=True)
    precond = load_surrogate(a.precond_model, a.device, keep_on_device=False) if (a.model == "solver" and a.sampler in ("gpcn", "blocked")) else None
    merr = None
    if a.model_err:
        merr = estimate_model_error(cfg, kl, d, predict, parse_range(a.err_cases),
                                    cfg.times[-1] if a.design == "targeted" else a.t_obs)
        json.dump(merr, open(f"{a.out}/model_error.json", "w"), indent=1); print("model error", merr)
    cases = parse_range(a.cases) if a.cases else [a.case]
    design = None
    if a.design == "targeted":
        design = targeted_design(cfg, kl, d, parse_range(a.design_cases), lead=a.lead, ru_lim=a.ru_max)
        json.dump(design, open(f"{a.out}/design.json", "w"), indent=1)
    rows = []
    for ck in cases:
        a_site = argparse.Namespace(**vars(a))
        if design:
            a_site.t_obs, a_site.t_decide = design[ck]["t_obs"], design[ck]["t_decide"]
        fp = f"{a.out}/site_{ck:03d}.json"; fps = f"{a.out}/site_{ck:03d}_short.json"
        if len(cases) > 1 and not a.map_only and os.path.exists(fp):   # resume: finished site
            res = json.load(open(fp))
            unconv = not (res.get("mcmc", {}).get("rhat_max", 9) <= 1.05 and res.get("mcmc", {}).get("ess_min", 0) >= 200)
            if a.redo_iters and unconv and not res.get("redo"):   # final pass: redo sites that missed the R-hat/ESS gate
                prev = f"{a.out}/site_{ck:03d}_pre_redo.json"
                if not os.path.exists(prev):
                    dump_json(res, prev)
                os.makedirs(f"{a.out}/ckpt", exist_ok=True)
                a_site.iters, a_site.burn = a.redo_iters, a.redo_burn
                a_site.ckpt = f"{a.out}/ckpt/site_{ck:03d}_it{a.redo_iters}"
                print(f"site {ck}: unconverged (R-hat {res['mcmc']['rhat_max']:.3f}, ESS {res['mcmc']['ess_min']:.0f}); "
                      f"redo with {a.redo_iters} it, sampler {a.sampler}", flush=True)
                res, arrays = back_analyse(cfg, kl, d, ck, predict, a_site, merr, precond_predict=precond)
                res.update(t_obs=a_site.t_obs, t_decide=a_site.t_decide, redo=True, redo_from=prev)
                res["model"] = a.model; res["model_err"] = merr
                np.savez_compressed(f"{a.out}/site_{ck:03d}_chains.npz", xi=arrays["chains"], phi=arrays["phi_trace"], beta=arrays["beta"])
                dump_json(res, fp)
                for f_ in glob.glob(f"{a.out}/ckpt/site_{ck:03d}_*"):
                    os.remove(f_)
                print(f"site {ck}: redo Rhat {res['mcmc']['rhat_max']:.3f} ESS {res['mcmc']['ess_min']:.0f}", flush=True)
                rows.append(res); continue
            if a.redo_iters or res.get("mcmc", {}).get("sampler") == a.sampler:
                rows.append(res); print(f"site {ck}: loaded from {fp}", flush=True); continue
        os.makedirs(f"{a.out}/ckpt", exist_ok=True)
        ck_of = lambda it: f"{a.out}/ckpt/site_{ck:03d}_it{it}"
        short_done = (a.rerun_rhat and len(cases) > 1 and os.path.exists(fps)
                      and json.load(open(fps)).get("mcmc", {}).get("sampler") == a.sampler)
        if short_done:                                     # resume: short run finished and failed R-hat -> long run
            res = json.load(open(fps))
            print(f"site {ck}: short run already done (R-hat {res['mcmc']['rhat_max']:.3f}); continuing long rerun", flush=True)
        else:
            a_site.ckpt = ck_of(a.iters)
            res, arrays = back_analyse(cfg, kl, d, ck, predict, a_site, merr, precond_predict=precond)
        if short_done or (a.rerun_rhat and len(cases) > 1 and not a.map_only
                          and not (res["mcmc"]["rhat_max"] <= a.rerun_rhat)):
            if not short_done:
                res.update(t_obs=a_site.t_obs, t_decide=a_site.t_decide)
                dump_json(res, fps)
                print(f"site {ck}: R-hat {res['mcmc']['rhat_max']:.3f} > {a.rerun_rhat}; rerun with {a.rerun_iters} it", flush=True)
            a_site.iters, a_site.burn = a.rerun_iters, a.rerun_burn
            a_site.ckpt = ck_of(a.rerun_iters)
            res, arrays = back_analyse(cfg, kl, d, ck, predict, a_site, merr, precond_predict=precond)
            res["rerun"] = True
        if a.map_only:
            np.savez(f"{a.out}/map_{ck:03d}.npz", **{k: v for k, v in res.items() if k != "case"}); continue
        res.update(t_obs=a_site.t_obs, t_decide=a_site.t_decide)
        res["model"] = a.model; res["model_err"] = merr
        rows.append(res)
        if len(cases) == 1:
            json.dump(res, open(f"{a.out}/inverse_results.json", "w"), indent=1)
            np.savez_compressed(f"{a.out}/chains.npz", xi=arrays["chains"], phi=arrays["phi_trace"], beta=arrays["beta"])
            print(json.dumps(res, indent=1)); plot(cfg, a, arrays, a.out)
        else:
            np.savez_compressed(f"{a.out}/site_{ck:03d}_chains.npz", xi=arrays["chains"], phi=arrays["phi_trace"], beta=arrays["beta"])
            dump_json(res, f"{a.out}/site_{ck:03d}.json")     # written last: its presence marks the site complete
            for f_ in glob.glob(f"{a.out}/ckpt/site_{ck:03d}_*"):   # site saved: its checkpoints are no longer needed
                os.remove(f_)
            print(f"site {ck}: true {res['settle_final_true_mm']:.0f} post {res['settle_final_post_mm']} "
                  f"ru_true {res['ru_true']:.2f} P_safe {res['P_safe_post']:.2f} Rhat {res['mcmc']['rhat_max']:.2f} "
                  f"ESS {res['mcmc']['ess_min']:.0f} ({res['mcmc_seconds']:.0f}s)", flush=True)
    if len(cases) > 1:
        summ = summarise(rows); summ["args"] = vars(a); summ["model_err"] = merr
        dump_json(summ, f"{a.out}/calibration_summary.json")
        print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
