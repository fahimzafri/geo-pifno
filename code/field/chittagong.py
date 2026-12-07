"""Field case: Chittagong Port container yard, PVD + surcharge preload (Dhar, Siddique & Ameen 2011, IJGCH 2(2)).

Modelling assumptions: field_data/chittagong/ASSUMPTIONS.md (approved by the author 2026-12-02).

    python field/chittagong.py load                          # raw xls -> field_data/chittagong/processed/plates.csv
    python field/chittagong.py data  --n_train 1000 --n_test 100 --out data/site_chittagong.npz
    python train_st.py --data data/site_chittagong.npz --backbone fno2d ... --out runs/site_chittagong_st2d
    python field/chittagong.py analyse --model runs/site_chittagong_st2d/model.pt --out runs/field_chittagong

Unknowns per plate: KL coefficients of ln k (64), smear ratio k_s/k (uniform 0.17-0.6 via a standard-normal latent),
and the settlement-scale factor m_v,eff (lognormal). The operator is trained with m_v = m_v0, so it maps ln c (through
ln k with m_v0) to u; settlement = m_v,eff * sum(q - u) dz, i.e. thickness/compressibility only scale the settlement.
"""
import argparse, dataclasses, json, os, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from config import Config                                   # noqa: E402
from fields import KLField, drain_layout                    # noqa: E402
from solver import solve                                    # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(ROOT, "field_data", "chittagong", "raw", "IJGCH_2_2_1.xls")
PROC = os.path.join(ROOT, "field_data", "chittagong", "processed")

SPACING = 1.13            # m, plane-strain 2B = D = 1.13 x 1.0 m (square pattern)
T_FILL, Q_SITE = 11.0, 56.0
KV_LAB = 0.047 / 365.0    # m/day, design k_v (Dhar et al. 2011)
SR_RANGE = (0.17, 0.6)
MV0, MV_SIG = 1.0e-3, 0.7


def site_cfg():
    return dataclasses.replace(Config(), width=4 * SPACING, depth=7.0, t_end=96.0, bottom_drained=True,
                               kh_over_kv=1.53, mv=MV0, log_k_mean=float(np.log(KV_LAB)), log_k_std=1.0,
                               drain_spacing_range=(SPACING, SPACING), drain_depth_frac_range=(1.0, 1.0),
                               smear_ratio_range=SR_RANGE, q_total_range=(Q_SITE, Q_SITE))


def site_load(cfg):
    return np.interp(cfg.times, [0.0, T_FILL, 1e9], [0.0, Q_SITE, Q_SITE])


# ----------------------------------------------------------------------------------------------- load
def load_plates():
    if not os.path.exists(RAW):                            # raw xls not shipped: use the unchanged processed copy (same order)
        import csv
        plates = {}
        for row in csv.DictReader(open(os.path.join(PROC, "plates.csv"))):
            d, s = plates.setdefault(row["plate"], ([], []))
            d.append(float(row["day_after_fill"])); s.append(float(row["settlement_mm"]))
        return {k: (np.array(d), np.array(s)) for k, (d, s) in plates.items()}
    import pandas as pd
    x = pd.read_excel(RAW, sheet_name="Figure 13", header=None)
    ids = x.iloc[3, 1:].astype(float).astype(int).tolist()
    body = x.iloc[4:, :].apply(pd.to_numeric, errors="coerce")
    day = body.iloc[:, 0].to_numpy()
    plates = {}
    for j, pid in enumerate(ids):
        s = body.iloc[:, j + 1].to_numpy()
        ok = ~np.isnan(s) & ~np.isnan(day)
        plates[f"SP{pid}"] = (day[ok], s[ok])
    return plates


def cmd_load(a):
    plates = load_plates(); os.makedirs(PROC, exist_ok=True)
    with open(os.path.join(PROC, "plates.csv"), "w") as fh:
        fh.write("plate,day_after_fill,settlement_mm\n")
        for k, (d, s) in plates.items():
            for di, si in zip(d, s):
                fh.write(f"{k},{di:g},{si:g}\n")
    summ = {k: dict(n=int(len(d)), last_day=float(d.max()), s0=float(s[0]), s_last=float(s[-1])) for k, (d, s) in plates.items()}
    json.dump(summ, open(os.path.join(PROC, "plates_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------- data
def _solve(args):
    cfg, c = args
    return solve(cfg, c).astype(np.float32)


def cmd_data(a):
    cfg = site_cfg(); kl = KLField(cfg); q = site_load(cfg)
    print(f"site KL energy {kl.energy:.2f}")
    drain, smear = drain_layout(cfg, SPACING, 1.0)
    out = {}
    for split, n, seed in [("train", a.n_train, 21), ("test", a.n_test, 22)]:
        rng = np.random.default_rng(seed)
        xi = kl.sample_xi(rng, n); sr = rng.uniform(*SR_RANGE, n)
        lke = kl.log_k(xi) + np.log(sr)[:, None, None] * smear[None]
        cases = [dict(log_k_eff=lke[i], drain=drain, q=q) for i in range(n)]
        t0 = time.time()
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            U = p.map(_solve, [(cfg, c) for c in cases], chunksize=8)
        out.update({f"{split}_xi": xi, f"{split}_log_k_eff": lke.astype(np.float32), f"{split}_smear_ratio": sr,
                    f"{split}_drain": np.repeat(drain[None], n, 0), f"{split}_q": np.repeat(q[None], n, 0).astype(np.float32),
                    f"{split}_u": np.stack(U), f"{split}_solve_time_per_case": (time.time() - t0) * a.workers / n})
    kw = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
    out["cfg_json"] = json.dumps(kw)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **out); print("saved", a.out)


# ----------------------------------------------------------------------------------------------- analyse
def asaoka(day, s, T, dt=1.0):
    """Asaoka (1978) final-settlement estimate from readings up to day T (resampled at dt)."""
    m = day <= T
    if m.sum() < 4:
        return None
    g = np.arange(day[m].min(), day[m].max() + 1e-9, dt)
    si = np.interp(g, day[m], s[m])
    if len(si) < 4:
        return None
    b1, b0 = np.polyfit(si[:-1], si[1:], 1)
    return float(b0 / (1 - b1)) if b1 < 1 else None


def cmd_analyse(a):
    """Blind-forecast back-analysis of every plate at each cut-off T, for one discrepancy model:
    none  : likelihood noise = measurement (sig_meas) + surrogate error only
    white : + independent discrepancy N(0, sigma_d^2), sigma_d inferred (lognormal prior)
    gp    : + time-correlated discrepancy, zero-mean GP with exponential correlation (length ell days), sigma_d inferred;
            forecasts condition the discrepancy on the calibration-window residuals (Kennedy & O'Hagan 2001)
    creep : + secondary compression S_alpha * log10(t / t_p) for t > t_p (end of primary = 95% of the model's
            primary settlement), S_alpha = C_alpha_eps * H (mm per log cycle) inferred (lognormal prior)
    """
    import torch
    from fno3d import SpaceTimeOperator, superpose
    torch.manual_seed(0); torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    cfg = site_cfg(); kl = KLField(cfg); q = site_load(cfg)
    drain, smear = drain_layout(cfg, SPACING, 1.0)
    ck = torch.load(a.model, map_location="cpu")
    m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck["backbone"])
    m.load_state_dict(ck["model"]); m.eval(); st = ck["stats"]
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32)
    smear_t = torch.tensor(smear, dtype=torch.float32); drain_t = torch.tensor(drain)
    q_t = torch.tensor(q, dtype=torch.float32); nk = cfg.n_kl
    t_model = np.concatenate([[0.0], cfg.times]); tm_t = torch.tensor(cfg.times, dtype=torch.float32)
    # Duhamel matrix for the fixed site load: u_bar = Dq @ G_bar, exact because superposition is linear
    dq = np.diff(np.concatenate([[0.0], q])); nt = cfg.nt
    Dq = torch.tensor(np.array([[dq[n - k] if n >= k else 0.0 for k in range(nt)] for n in range(nt)]), dtype=torch.float32)
    V = a.discrepancy; extra = {"none": 0, "white": 1, "gp": 1, "creep": 1, "creep_gp": 2}[V]
    nz_ = nk + 2 + extra
    IC = nz_ - 2 if V == "creep_gp" else nz_ - 1          # latent index of S_alpha (creep); sigma_d is always last

    def sr_of(eta):
        return SR_RANGE[0] + (SR_RANGE[1] - SR_RANGE[0]) * 0.5 * (1 + torch.erf(eta / np.sqrt(2)))

    def sd_of(e):
        return torch.exp(np.log(a.sd_median) + a.sd_logsd * e)

    def salpha_of(e):
        return torch.exp(np.log(a.salpha_median) + a.salpha_logsd * e)

    def forward_g(z):
        """Primary-consolidation mean surface settlement (C, nt) in mm, and ln k fields."""
        C = z.shape[0]; xi, e_sr, e_mv = z[:, :nk], z[:, nk], z[:, nk + 1]
        lk = cfg.log_k_mean + cfg.log_k_std * (xi @ phi.T).reshape(C, cfg.nz, cfg.nx)
        lk = lk + torch.log(sr_of(e_sr))[:, None, None] * smear_t
        G = m.step_response((lk - st["mu"]) / st["sd"], drain_t.expand(C, -1, -1))
        Gbar = G.sum(2).mean(-1)                                    # (C, nt): sum over z, mean over x
        ubar = Gbar @ Dq.T                                          # Duhamel superposition of the depth-summed response
        mv = MV0 * torch.exp(MV_SIG * e_mv)
        s = 1000 * mv[:, None] * (q_t[None] * cfg.nz - ubar) * cfg.dz
        return s, lk

    forward_full = torch.no_grad()(forward_g)

    def forward(z, chunk=128):
        """No-grad forward in chunks: the full posterior (thousands of draws) at once needs tens of GB (2026-12-04 fix)."""
        if z.shape[0] <= chunk:
            return forward_full(z)
        outs = [forward_full(z[i:i + chunk]) for i in range(0, z.shape[0], chunk)]
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    def interp_w(tq):
        i = np.clip(np.searchsorted(t_model, tq) - 1, 0, len(t_model) - 2)
        w = (tq - t_model[i]) / (t_model[i + 1] - t_model[i])
        return torch.tensor(i), torch.tensor(w, dtype=torch.float32)

    def at(s, iw):
        i, w = iw
        s0 = torch.cat([torch.zeros(s.shape[0], 1), s], 1)
        return s0[:, i] * (1 - w) + s0[:, i + 1] * w

    def creep(z, s, tq):
        """Secondary compression at query times tq (tensor). t_p = first model time with s >= 0.95 s(t_end)."""
        if V not in ("creep", "creep_gp"):
            return torch.zeros(s.shape[0], len(tq))
        reach = s >= 0.95 * s[:, -1:]
        tp = tm_t[reach.float().argmax(1)].clamp(min=T_FILL)
        return salpha_of(z[:, IC])[:, None] * torch.log10(torch.maximum(tq[None], tp[:, None]) / tp[:, None])

    # surrogate error on held-out site cases (settlement, mm)
    merr = None
    if a.model_err and a.data:
        d = np.load(a.data)
        lk_te = torch.tensor(d["test_log_k_eff"][:100]); u_te = d["test_u"][:100]
        with torch.no_grad():
            G = m.step_response((lk_te - st["mu"]) / st["sd"], torch.tensor(d["test_drain"][:100]))
            u_hat = superpose(G, q_t.expand(len(lk_te), -1)).numpy()
        sh = 1000 * MV0 * (q[None, :, None, None] - u_hat).sum(2).mean(-1) * cfg.dz
        stt = 1000 * MV0 * (q[None, :, None, None] - u_te).sum(2).mean(-1) * cfg.dz
        e = (sh - stt)[:, cfg.times <= 70]
        merr = dict(rmse_mm=float(np.sqrt((e ** 2).mean())), rel_rmse=float(np.sqrt((e ** 2).mean()) / np.abs(stt).mean()), n=100)
        print("surrogate error", merr, flush=True)
    rel = merr["rel_rmse"] if merr else 0.0

    plates = load_plates()
    if a.plates:
        plates = {k: v for k, v in plates.items() if k in a.plates.split(",")}
    os.makedirs(a.out, exist_ok=True)
    rows = []; done = set(); fr = f"{a.out}/field_results.json"
    if os.path.exists(fr):                                 # resume: keep rows finished with the same sampler
        rows = [r for r in json.load(open(fr))["rows"] if (r.get("mcmc") or {}).get("sampler", "pcn") == a.sampler]
        if a.redo_unconverged:                             # final pass: drop rows that missed the R-hat/ESS gate so they rerun
            bad = [r for r in rows if not ((r.get("mcmc") or {}).get("rhat_max", 9) <= 1.05 and (r.get("mcmc") or {}).get("ess_min", 0) >= 200)
                   and (r.get("mcmc") or {}).get("iters", 0) < a.iters]
            if bad:
                prev = f"{a.out}/field_results_pre_redo.json"
                if not os.path.exists(prev):
                    json.dump(json.load(open(fr)), open(prev, "w"), indent=1)
                rows = [r for r in rows if r not in bad]
                print(f"redo: {len(bad)} unconverged rows: {[(r['plate'], r['T']) for r in bad]}", flush=True)
        done = {(r["plate"], float(r["T"])) for r in rows}
        print(f"resuming: {len(rows)} rows already done", flush=True)
    os.makedirs(f"{a.out}/ckpt", exist_ok=True)
    for name, (day, s_obs) in plates.items():
        t_obs = T_FILL + day; ta_t = torch.tensor(t_obs, dtype=torch.float32)
        sig_all = np.sqrt(a.sig_meas ** 2 + (rel * s_obs) ** 2)
        for T in a.T:
            mk = day <= T
            if mk.sum() < 2 or (name, float(T)) in done:
                continue
            row_seed = zlib.crc32(f"{V}|{name}|{float(T):g}".encode()) % 2 ** 31   # deterministic across restarts
            rng = np.random.default_rng(row_seed); ck_base = f"{a.out}/ckpt/{name}_T{float(T):g}"
            iw = interp_w(t_obs[mk]); obs = torch.tensor(s_obs[mk], dtype=torch.float32)
            sig = torch.tensor(sig_all[mk], dtype=torch.float32); tc = ta_t[mk]
            Kc = torch.exp(-(tc[:, None] - tc[None, :]).abs() / a.ell)

            def nll_g(z, fwd=forward_g):
                s, _ = fwd(z)
                r_ = at(s, iw) + creep(z, s, tc) - obs
                if V in ("none", "creep"):
                    return 0.5 * ((r_ / sig) ** 2).sum(1)
                if V == "white":
                    var = sig[None] ** 2 + sd_of(z[:, -1])[:, None] ** 2
                    return 0.5 * (r_ ** 2 / var).sum(1) + 0.5 * torch.log(var).sum(1)
                S = torch.diag(sig ** 2)[None] + (sd_of(z[:, -1]) ** 2)[:, None, None] * Kc[None]
                L = torch.linalg.cholesky(S)
                w = torch.cholesky_solve(r_[..., None], L)[..., 0]
                return 0.5 * (r_ * w).sum(1) + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)

            def nll(z):
                with torch.no_grad():
                    return nll_g(z, forward)

            C = a.chains; t0 = time.time(); diag = {}
            if a.sampler in ("blocked", "hmc"):
                from mcmc import blocked_pcn, precond_hmc, rhat_ess, save_atomic
                if os.path.exists(ck_base + ".map.pt"):           # resume: reuse the saved mode and Jacobian
                    M = torch.load(ck_base + ".map.pt", weights_only=False); zm, Jm = M["zm"], M["Jm"]
                    t0 -= M["map_seconds"]; print(f"  {name} T={T}: loaded mode search", flush=True)
                else:
                    torch.manual_seed(row_seed)
                    x = torch.randn(C, nz_).requires_grad_(True); opt = torch.optim.Adam([x], lr=0.05)
                    for _ in range(a.map_steps):
                        o = nll_g(x) + 0.5 * (x ** 2).sum(1); opt.zero_grad(); o.sum().backward(); opt.step()
                    with torch.no_grad():
                        o = nll_g(x) + 0.5 * (x ** 2).sum(1)
                    zm = x[o.argmin()].detach().clone()
                    Jm = torch.autograd.functional.jacobian(
                        lambda v: ((at(forward_g(v[None])[0], iw) + creep(v[None], forward_g(v[None])[0], tc)) / sig)[0], zm).double()
                    save_atomic(dict(zm=zm, Jm=Jm, map_seconds=time.time() - t0), ck_base + ".map.pt")
                Hn = (Jm.T @ Jm).numpy(); Hn[np.arange(nk, nz_), np.arange(nk, nz_)] += 1e3   # parameters always informed
                ev, Vv = np.linalg.eigh(Hn); oo = np.argsort(ev)[::-1]; ev, Vv = ev[oo], Vv[:, oo]
                rr = max(int((ev > a.eig_min).sum()), nz_ - nk)
                Lap = np.linalg.cholesky(np.linalg.inv(Jm.T.numpy() @ Jm.numpy() + np.eye(nz_)))
                z0 = torch.tensor(zm.numpy()[None] + 1.5 * np.random.default_rng(1).standard_normal((C, nz_)) @ Lap.T, dtype=torch.float32)
                if a.sampler == "hmc":                          # gradients of the full likelihood through the surrogate

                    def nll_grad(x):
                        xf = x.float().detach().requires_grad_(True); ph = nll_g(xf)
                        gr, = torch.autograd.grad(ph.sum(), xf)
                        return ph.detach().double(), gr.double()
                    out = precond_hmc(nll_grad, z0.double(), Lap, a.iters, a.burn, n_leap=a.n_leap, thin=a.thin, seed=row_seed,
                                      ckpt_path=ck_base + ".chain.pt", ckpt_every=a.ckpt_every)
                    out["acc_r"], out["acc_c"] = out["acc"], None; rr = None
                else:
                    out = blocked_pcn(nll, z0, Vv[:, :rr], Vv[:, rr:], a.iters, a.burn, thin=a.thin, seed=row_seed,
                                      ckpt_path=ck_base + ".chain.pt", ckpt_every=a.ckpt_every)
                if out.get("resumed_at") is not None:
                    t0 = time.time() - out["elapsed"]           # wall-clock of the sampler across restarts
                ch = out["chains"]; acc_h = [out["acc_r"]] * (a.iters + 1)
                post = ch.reshape(-1, nz_)
                sfin = at(forward(post)[0], interp_w(t_obs[-1:]))[:, 0].reshape(ch.shape[0], C).numpy()
                dz = [rhat_ess(ch[:, :, j].numpy()) for j in range(nz_)]
                rf = rhat_ess(sfin)
                diag = dict(sampler=a.sampler, r=rr, n_leap=(a.n_leap if a.sampler == "hmc" else None), n_grad=out.get("n_grad"), resumed_at=out.get("resumed_at"), seed=row_seed, acc_r=out["acc_r"], acc_c=out["acc_c"], chains=C, iters=a.iters, burn=a.burn,
                            rhat_max=float(max(v[0] for v in dz + [rf])), ess_min=float(min(v[1] for v in dz + [rf])),
                            rhat_final=rf[0], ess_final=rf[1],
                            rhat_params=[dz[j][0] for j in range(nk, nz_)], ess_params=[dz[j][1] for j in range(nk, nz_)])
                samples = [post]
            else:
                z = torch.randn(C, nz_); cur = nll(z)
                beta = torch.full((C,), 0.2); acc_h, samples = [], []
                for it in range(a.iters):
                    prop = torch.sqrt(1 - beta[:, None] ** 2) * z + beta[:, None] * torch.randn(C, nz_)
                    pp = nll(prop); acc = torch.rand(C).log() < (cur - pp)
                    z[acc] = prop[acc]; cur[acc] = pp[acc]; acc_h.append(acc.float().mean().item())
                    if it < a.burn:
                        beta = torch.clamp(beta * torch.exp(0.05 * (acc.float() - 0.25)), 0.01, 1.0)
                    elif it % 10 == 0:
                        samples.append(z.clone())
            post = torch.cat(samples)
            s_post, lk_post = forward(post)
            s_mod = (at(s_post, interp_w(t_obs)) + creep(post, s_post, ta_t)).numpy().astype(np.float64)
            # posterior predictive of the READINGS (model + discrepancy + measurement noise)
            pred = s_mod + rng.standard_normal(s_mod.shape) * sig_all
            par = None
            if V == "white":
                sdv = sd_of(post[:, -1]).numpy().astype(np.float64)
                pred = pred + rng.standard_normal(s_mod.shape) * sdv[:, None]
                par = [float(v) for v in np.percentile(sdv, [5, 50, 95])]
            elif V == "creep":
                par = [float(v) for v in np.percentile(salpha_of(post[:, IC]).numpy(), [5, 50, 95])]
            elif V in ("gp", "creep_gp"):
                ta = t_obs.astype(np.float64); Ka = np.exp(-np.abs(ta[:, None] - ta[None, :]) / a.ell)
                ic, Ic = np.nonzero(mk)[0], np.arange(len(ta))
                sdv = sd_of(post[:, -1]).numpy().astype(np.float64); par = [float(v) for v in np.percentile(sdv, [5, 50, 95])]
                Dc = np.diag(sig_all[ic] ** 2)
                for j in range(len(post)):
                    v2 = sdv[j] ** 2
                    Kcc = v2 * Ka[np.ix_(ic, ic)] + Dc; Kac = v2 * Ka[np.ix_(Ic, ic)]
                    A = np.linalg.solve(Kcc, Kac.T).T
                    mu = A @ (s_obs[ic] - s_mod[j, ic]); cov = v2 * Ka - A @ Kac.T
                    cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(len(ta))
                    pred[j] = s_mod[j] + mu + np.linalg.cholesky(cov) @ rng.standard_normal(len(ta)) + rng.standard_normal(len(ta)) * sig_all
            lo, md, hi = np.percentile(pred, [5, 50, 95], axis=0)
            q25, q75 = np.percentile(pred, [25, 75], axis=0)
            f = ~mk
            r = dict(mcmc=diag, plate=name, T=T, discrepancy=V, n_used=int(mk.sum()), n_forecast=int(f.sum()),
                     accept=float(np.mean(acc_h[a.burn:])), seconds=time.time() - t0, extra_param_post=par,
                     extra_param_name={"white": "sigma_d_mm", "gp": "sigma_d_mm", "creep_gp": "sigma_d_mm", "creep": "S_alpha_mm_per_log_cycle"}.get(V),
                     salpha_post=([float(v) for v in np.percentile(salpha_of(post[:, IC]).numpy(), [5, 50, 95])] if V == "creep_gp" else None),
                     cover90_forecast=float(np.mean((lo[f] <= s_obs[f]) & (s_obs[f] <= hi[f]))) if f.any() else None,
                     cover50_forecast=float(np.mean((q25[f] <= s_obs[f]) & (s_obs[f] <= q75[f]))) if f.any() else None,
                     width90_forecast_mm=float(np.mean(hi[f] - lo[f])) if f.any() else None,
                     mae_forecast_mm=float(np.mean(np.abs(md[f] - s_obs[f]))) if f.any() else None,
                     bias_forecast_mm=float(np.mean(md[f] - s_obs[f])) if f.any() else None,
                     final_obs_mm=float(s_obs[-1]), final_post_mm=[float(lo[-1]), float(md[-1]), float(hi[-1])],
                     asaoka_final_mm=asaoka(day, s_obs, T),
                     sr_post=[float(v) for v in np.percentile(sr_of(post[:, nk]).numpy(), [5, 50, 95])],
                     mv_post=[float(v) for v in np.percentile((MV0 * torch.exp(MV_SIG * post[:, nk + 1])).numpy(), [5, 50, 95])],
                     kv_geo_mean_post_m_per_yr=[float(v) for v in np.percentile((torch.exp(lk_post.mean((1, 2))) * 365).numpy(), [5, 50, 95])],
                     band_t=t_obs.tolist(), band=[lo.tolist(), md.tolist(), hi.tolist()],
                     model_band=[v.tolist() for v in np.percentile(s_mod, [5, 50, 95], axis=0)], obs=s_obs.tolist())
            rows.append(r)
            print(f"[{V}] {name} T={T:>4}: cover90 {r['cover90_forecast']}, MAE {r['mae_forecast_mm']}, bias {r['bias_forecast_mm']}, "
                  f"final obs {r['final_obs_mm']:.0f} post {np.round(r['final_post_mm'])} Asaoka {r['asaoka_final_mm']} "
                  f"extra {par} Rhat {diag.get('rhat_max', float('nan')):.2f} ESS {diag.get('ess_min', float('nan')):.0f} ({r['seconds']:.0f}s)", flush=True)
            json.dump(dict(rows=rows, model_err=merr, args=vars(a)), open(fr + ".tmp", "w"), indent=1)
            os.replace(fr + ".tmp", fr)                    # atomic: a crash never leaves a half-written file
            for f_ in (ck_base + ".map.pt", ck_base + ".chain.pt"):
                if os.path.exists(f_):
                    os.remove(f_)
    json.dump(summarise_field(rows, a.T), open(f"{a.out}/field_summary.json", "w"), indent=1)
    print(json.dumps(summarise_field(rows, a.T), indent=1))


def summarise_field(rows, Ts):
    summ = {}
    for T in Ts:
        R = [r for r in rows if r["T"] == T and r["n_forecast"] > 0]
        if not R:
            continue
        asa = [(abs(r["asaoka_final_mm"] - r["final_obs_mm"]), abs(r["final_post_mm"][1] - r["final_obs_mm"]))
               for r in R if r["asaoka_final_mm"] is not None and 0 < r["asaoka_final_mm"] < 2000]
        summ[str(T)] = dict(
            n_plates=len(R),
            cover90_forecast_mean=float(np.mean([r["cover90_forecast"] for r in R])),
            cover50_forecast_mean=float(np.mean([r["cover50_forecast"] for r in R])),
            width90_forecast_mm_mean=float(np.mean([r["width90_forecast_mm"] for r in R])),
            mae_forecast_mm_mean=float(np.mean([r["mae_forecast_mm"] for r in R])),
            bias_forecast_mm_mean=float(np.mean([r["bias_forecast_mm"] for r in R])),
            final_abs_err_mm_mean=float(np.mean([abs(r["final_post_mm"][1] - r["final_obs_mm"]) for r in R])),
            final_in_90=int(sum(r["final_post_mm"][0] <= r["final_obs_mm"] <= r["final_post_mm"][2] for r in R)),
            asaoka_n_valid=len(asa),
            asaoka_final_abs_err_mm_mean=float(np.mean([x[0] for x in asa])) if asa else None,
            ours_final_abs_err_mm_same_plates=float(np.mean([x[1] for x in asa])) if asa else None,
            extra_param_median=(float(np.median([r["extra_param_post"][1] for r in R])) if R[0]["extra_param_post"] else None),
            kv_post_median_m_per_yr=float(np.median([r["kv_geo_mean_post_m_per_yr"][1] for r in R])),
            sr_post_median=float(np.median([r["sr_post"][1] for r in R])))
    return summ


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("load")
    p = sub.add_parser("data"); p.add_argument("--n_train", type=int, default=1000); p.add_argument("--n_test", type=int, default=100)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--out", default="data/site_chittagong.npz")
    p = sub.add_parser("analyse"); p.add_argument("--model", required=True); p.add_argument("--data", default="data/site_chittagong.npz")
    p.add_argument("--T", type=float, nargs="+", default=[5, 10, 20]); p.add_argument("--chains", type=int, default=8)
    p.add_argument("--iters", type=int, default=1500); p.add_argument("--burn", type=int, default=500)
    p.add_argument("--sig_meas", type=float, default=5.0); p.add_argument("--model_err", action="store_true")
    p.add_argument("--discrepancy", choices=["none", "white", "gp", "creep", "creep_gp"], default="none")
    p.add_argument("--salpha_median", type=float, default=35.0, help="prior median of C_alpha_eps*H, mm per log cycle")
    p.add_argument("--salpha_logsd", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=0); p.add_argument("--plates", default="")
    p.add_argument("--ell", type=float, default=10.0); p.add_argument("--sd_median", type=float, default=10.0)
    p.add_argument("--sd_logsd", type=float, default=1.0)
    p.add_argument("--sampler", choices=["pcn", "blocked", "hmc"], default="pcn")
    p.add_argument("--thin", type=int, default=10); p.add_argument("--map_steps", type=int, default=200)
    p.add_argument("--eig_min", type=float, default=1.0)
    p.add_argument("--n_leap", type=int, default=8, help="hmc: max leapfrog steps")
    p.add_argument("--ckpt_every", type=float, default=60.0, help="blocked sampler: seconds between state checkpoints")
    p.add_argument("--redo_unconverged", action="store_true", help="rerun rows with R-hat>1.05 or ESS<200 (longer --iters)")
    p.add_argument("--out", default="runs/field_chittagong")
    a = ap.parse_args()
    {"load": cmd_load, "data": cmd_data, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
