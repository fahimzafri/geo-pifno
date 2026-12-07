"""Field case 2: Haarajoki test embankment, Finland (Lojander & Vepsalainen 2001, Finnra Reports 54/2001).

Modelling assumptions: field_data/haarajoki/ASSUMPTIONS.md.
Digitized data: field_data/haarajoki/processed (code/field/haarajoki_digitize.py; README.md there).

    python field/haarajoki.py data --section pvd     --out data/site_haarajoki_pvd.npz
    python field/haarajoki.py data --section nodrain --out data/site_haarajoki_nodrain.npz
    python train_st.py --data data/site_haarajoki_pvd.npz --backbone fno2d ... --out runs/site_haarajoki_pvd_st2d
    python field/haarajoki.py analyse --section pvd --model runs/site_haarajoki_pvd_st2d/model.pt --discrepancy gp ...

Model (items refer to ASSUMPTIONS.md):
- 4 drain unit cells (2B = 1.128 m) x 22.2 m, 64 x 32 cells, drained top and base (items 1-4); no drains for the
  control section 35840 (item 18).
- Load = 2.5 m fill (51.75 kPa at the surface) times the 2-D elastic centreline stress profile (Osterberg 1957), applied
  as one step at model time 0 = day 15.5, the middle of the construction ramp 11.8-22.8.97 (items 9-11). The 0.4 m
  platform placed before the zero reading is ignored (item 10).
- Unknowns: KL coefficients of ln k (64), smear ratio k_s/k (uniform 0.05-0.6; PVD only), settlement scale m_v,eff
  (lognormal), plus the discrepancy parameters (items 5, 6, 8, 16).
- Data = settlement increments after a reference reading (item 10): day 43 (= model step 1) for the PVD section, day 70.5
  (= model step 2) for the control. The reference reading's error is common to all increments and enters the
  likelihood covariance as sig_meas^2 * 1 1^T.
- r_u decision test at the 7.2 m piezometer, midway between drains (items 13-14): r_u = excess / fill stress increment
  at that depth, for model and measurement alike.
"""
import argparse, csv, dataclasses, json, os, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from config import Config                                   # noqa: E402
from fields import KLField, drain_layout                    # noqa: E402
from solver import solve                                    # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROC = os.path.join(ROOT, "field_data", "haarajoki", "processed")

# ---- site constants (ASSUMPTIONS.md item numbers in brackets) -------------------------------------------------------
DEPTH = 22.2                         # m, clay base (1)
SPACING = 1.128                      # m, plane-strain 2B = De = 1.128 x 1.0 m square (3)
DRAIN_FRAC = 15.0 / 22.2             # 15 m drains (3)
SR_RANGE = (0.05, 0.6)               # k_s / k (5)
KV_MED = 3.12e-10 * 86400.0          # m/day, geometric mean of Heikkila's clay k_y (6)
KH_KV = 1.70                         # (6)
MV0, MV_SIG = 1.0e-3, 0.7            # 1/kPa (8)
H_FILL, H_PLAT, GAMMA = 2.9, 0.4, 20.7
Q_FILL = (H_FILL - H_PLAT) * GAMMA   # 51.75 kPa: the 2.5 m of fill placed after the zero reading (10)
CREST_HALF, SLOPE_W = 4.0, 2.0 * H_FILL
T_LOAD = 15.5                        # day of the (instantaneous) model load = middle of the 11.8-22.8.97 ramp (days 10-21)
T_END, NT = 1320.0, 48               # (11)
PIEZO_DEPTH, PIEZO_U0 = 7.2, None    # m; first reading read from the data file (13)
SECTIONS = dict(pvd=dict(ref_day=43.0, drains=True), nodrain=dict(ref_day=70.5, drains=False))


def osterberg_shape(z):
    """2-D elastic vertical stress under the embankment centreline / surface load (Osterberg 1957), full embankment
    geometry (crest 8 m, slopes 1:2, height 2.9 m); applied to the fill increment as a pure depth profile."""
    z = np.asarray(z, float); b, a = CREST_HALF, SLOPE_W
    a1 = np.arctan((a + b) / z) - np.arctan(b / z); a2 = np.arctan(b / z)
    return 2 / np.pi * (((a + b) / a) * (a1 + a2) - (b / a) * a2)


def site_cfg(section):
    base = Config()
    z = (np.arange(base.nz) + 0.5) * DEPTH / base.nz
    drains = SECTIONS[section]["drains"]
    return dataclasses.replace(base, width=4 * SPACING, depth=DEPTH, t_end=T_END, nt=NT, bottom_drained=True,
                               kh_over_kv=KH_KV, mv=MV0, log_k_mean=float(np.log(KV_MED)), log_k_std=1.0,
                               drain_spacing_range=(SPACING, SPACING),
                               drain_depth_frac_range=(DRAIN_FRAC, DRAIN_FRAC) if drains else (0.0, 0.0),
                               smear_ratio_range=SR_RANGE if drains else (1.0, 1.0), q_total_range=(Q_FILL, Q_FILL),
                               q_shape=tuple(osterberg_shape(z).tolist()))


def site_layout(cfg, section):
    if SECTIONS[section]["drains"]:
        return drain_layout(cfg, SPACING, DRAIN_FRAC)
    z = np.zeros((cfg.nz, cfg.nx), bool)
    return z, z.copy()


def site_load(cfg):
    return np.full(cfg.nt, Q_FILL)                          # step at model time 0 (= day T_LOAD)


def piezo_cell(cfg, drain):
    """Row of the 7.2 m gauge; column midway between two drain columns (centre of the drain square)."""
    iz = int(np.argmin(np.abs((np.arange(cfg.nz) + 0.5) * cfg.dz - PIEZO_DEPTH)))
    cols = np.nonzero(drain.any(0))[0]
    ix = int(round(0.5 * (cols[1] + cols[2]))) if len(cols) >= 3 else cfg.nx // 2
    return iz, ix


# ----------------------------------------------------------------------------------------------- observations
def _read(name):
    rows = [r for r in csv.reader(open(os.path.join(PROC, name))) if r and not r[0].startswith("#")]
    return rows[0], rows[1:]


def load_obs(section):
    """Settlement observations (day, mm) for the section, as listed in ASSUMPTIONS.md (item 12 / item 18), plus the reference reading."""
    if section == "pvd":
        _, r12 = _read("pvd_settlement_cl_fig12.csv"); _, r4 = _read("pvd_settlement_cl_fig4b.csv")
        d12 = np.array([float(r[1]) for r in r12]); s12 = np.array([float(r[2]) for r in r12])
        d4 = np.array([float(r[1]) for r in r4]); s4 = np.array([float(r[2]) for r in r4])
        late = d4 > d12.max() + 20.0                        # Fig 4b only beyond the Fig 12 record (935, 1118, 1301)
        day = np.concatenate([d12, d4[late]]); s = np.concatenate([s12, s4[late]])
        src = ["fig12"] * len(d12) + ["fig4b"] * int(late.sum())
        ref = float(np.interp(SECTIONS[section]["ref_day"], d12, s12))
    else:
        _, r5 = _read("nodrain_settlement_cl_fig5a.csv"); _, r4 = _read("nodrain_settlement_cl_fig4a.csv")
        d5 = np.array([float(r[0]) for r in r5]); s5 = np.array([float(r[1]) for r in r5])
        d4 = np.array([float(r[1]) for r in r4]); s4 = np.array([float(r[2]) for r in r4])
        ref = float(np.interp(SECTIONS[section]["ref_day"], d5, s5))
        # Fig 5a raster sampled every 55 days (2 model steps) after the reference, plus the vector Fig 4a dates >= 206
        dr = np.arange(SECTIONS[section]["ref_day"] + 55.0, d5.max(), 55.0)
        dr = dr[np.min(np.abs(dr[:, None] - d4[None, d4 >= 206]), 1) > 20]     # skip raster points next to vector dates
        day = np.concatenate([dr, d4[d4 >= 206]]); s = np.concatenate([np.interp(dr, d5, s5), s4[d4 >= 206]])
        src = ["fig5a"] * len(dr) + ["fig4a"] * int((d4 >= 206).sum())
    o = np.argsort(day); day, s = day[o], s[o]; src = [src[i] for i in o]
    keep = day > SECTIONS[section]["ref_day"]
    return day[keep], s[keep], [x for x, k in zip(src, keep) if k], ref


def load_piezo():
    """7.2 m gauge of Fig 6b (PVD, station 35883): (day, total pore pressure kPa); original gauge only."""
    _, rows = _read("pvd_pwp_fig6b.csv")
    d = np.array([[float(r[1]), float(r[3])] for r in rows if abs(float(r[0]) - 7.2) < 1e-6])
    return d[np.argsort(d[:, 0])]


# ----------------------------------------------------------------------------------------------- data
def _solve(args):
    cfg, c = args
    return solve(cfg, c).astype(np.float32)


def cmd_data(a):
    cfg = site_cfg(a.section); kl = KLField(cfg); q = site_load(cfg)
    print(f"site KL energy {kl.energy:.2f}")
    drain, smear = site_layout(cfg, a.section)
    out = {}
    for split, n, seed in [("train", a.n_train, 31), ("test", a.n_test, 32)]:
        rng = np.random.default_rng(seed + (0 if a.section == "pvd" else 100))
        xi = kl.sample_xi(rng, n)
        sr = rng.uniform(*SR_RANGE, n) if SECTIONS[a.section]["drains"] else np.ones(n)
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


# ----------------------------------------------------------------------------------------------- baselines
def asaoka_curve(day, s, T, t_q, dt=30.0):
    """Asaoka (1978): fit s_k = b0 + b1 s_{k-1} on readings up to T resampled every dt days, then march forward from
    the reading at T to the query times. Returns (final estimate, forecast at t_q) or (None, None)."""
    m = day <= T
    if m.sum() < 2:
        return None, None
    g = np.arange(day[m].min(), day[m].max() + 1e-9, dt)
    if len(g) < 4:
        return None, None
    si = np.interp(g, day[m], s[m])
    b1, b0 = np.polyfit(si[:-1], si[1:], 1)
    if not (0 < b1 < 1):
        return None, None
    fin = b0 / (1 - b1)
    k = np.maximum(t_q - g[-1], 0) / dt                    # s(g_end + k dt) = fin - (fin - s_end) b1^k
    return float(fin), fin - (fin - si[-1]) * b1 ** k


def hyperbolic_curve(day, s, T, t_q, t0, s0):
    """Hyperbolic method (Tan 1971): (t - t0)/(s - s0) = a + b (t - t0) fitted on readings in (t0, T]."""
    m = (day <= T) & (day > t0)
    if m.sum() < 2:
        return None, None
    x = day[m] - t0; y = x / np.maximum(s[m] - s0, 1e-6)
    b, a_ = np.polyfit(x, y, 1)
    if b <= 0 or a_ <= 0:
        return None, None
    tq = np.maximum(t_q - t0, 0)
    return float(s0 + 1 / b), s0 + tq / (a_ + b * tq)


# ----------------------------------------------------------------------------------------------- analyse
def cmd_analyse(a):
    """Blind-forecast back-analysis at each cut-off T for one discrepancy model (none, white, gp, creep, creep_gp), as in
    field/chittagong.py, on settlement increments after the reference reading."""
    import torch
    from fno3d import SpaceTimeOperator, superpose
    torch.manual_seed(0); torch.set_num_threads(a.threads or max(1, os.cpu_count() or 1))
    S = a.section; drains = SECTIONS[S]["drains"]
    cfg = site_cfg(S); kl = KLField(cfg); q = site_load(cfg)
    drain, smear = site_layout(cfg, S)
    ck = torch.load(a.model, map_location="cpu")
    m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck["backbone"])
    m.load_state_dict(ck["model"]); m.eval(); st = ck["stats"]
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32)
    smear_t = torch.tensor(smear, dtype=torch.float32); drain_t = torch.tensor(drain)
    nk = cfg.n_kl; shape = np.asarray(cfg.q_shape); sum_shape = float(shape.sum())
    t_model = np.concatenate([[0.0], cfg.times]); tm_t = torch.tensor(cfg.times, dtype=torch.float32)
    dq = np.diff(np.concatenate([[0.0], q])); nt = cfg.nt
    Dq = torch.tensor(np.array([[dq[n - k] if n >= k else 0.0 for k in range(nt)] for n in range(nt)]), dtype=torch.float32)
    iz, ix = piezo_cell(cfg, drain); dsig_p = float(Q_FILL * shape[iz])
    V = a.discrepancy; extra = {"none": 0, "white": 1, "gp": 1, "creep": 1, "creep_gp": 2}[V]
    np_ = 2 if drains else 1                                 # parameter latents: (smear,) m_v
    nz_ = nk + np_ + extra
    IC = nz_ - 2 if V == "creep_gp" else nz_ - 1            # latent of S_alpha; sigma_d is always last
    IMV = nk + np_ - 1

    def sr_of(eta):
        return SR_RANGE[0] + (SR_RANGE[1] - SR_RANGE[0]) * 0.5 * (1 + torch.erf(eta / np.sqrt(2)))

    def sd_of(e):
        return torch.exp(np.log(a.sd_median) + a.sd_logsd * e)

    def salpha_of(e):
        return torch.exp(np.log(a.salpha_median) + a.salpha_logsd * e)

    def forward_g(z, piezo=False):
        """Mean centreline-strip settlement (C, nt) in mm (model times), ln k fields, and optionally r_u at the gauge."""
        C = z.shape[0]; xi = z[:, :nk]
        lk = cfg.log_k_mean + cfg.log_k_std * (xi @ phi.T).reshape(C, cfg.nz, cfg.nx)
        if drains:
            lk = lk + torch.log(sr_of(z[:, nk]))[:, None, None] * smear_t
        G = m.step_response((lk - st["mu"]) / st["sd"], drain_t.expand(C, -1, -1))
        ubar = G.sum(2).mean(-1) @ Dq.T
        mv = MV0 * torch.exp(MV_SIG * z[:, IMV])
        s = 1000 * mv[:, None] * (torch.tensor(q, dtype=torch.float32)[None] * sum_shape - ubar) * cfg.dz
        if piezo:
            return s, lk, (G[:, :, iz, ix] @ Dq.T) / dsig_p
        return s, lk

    def forward(z, chunk=128, piezo=False):
        with torch.no_grad():
            outs = [forward_g(z[i:i + chunk], piezo) for i in range(0, z.shape[0], chunk)]
        return [torch.cat([o[j] for o in outs]) for j in range(len(outs[0]))]

    def interp_w(tq):
        i = np.clip(np.searchsorted(t_model, tq) - 1, 0, len(t_model) - 2)
        w = (tq - t_model[i]) / (t_model[i + 1] - t_model[i])
        return torch.tensor(i), torch.tensor(w, dtype=torch.float32)

    def at(s, iw):
        i, w = iw
        s0 = torch.cat([torch.zeros(s.shape[0], 1), s], 1)
        return s0[:, i] * (1 - w) + s0[:, i + 1] * w

    def creep(z, s, tq):
        """Secondary compression S_alpha log10(t/t_p) for t > t_p (model time); t_p = first model time with
        s >= 0.95 s(t_end); if never reached within the window, no creep."""
        if V not in ("creep", "creep_gp"):
            return torch.zeros(s.shape[0], len(tq))
        reach = s >= 0.95 * s[:, -1:]
        tp = torch.where(reach.any(1), tm_t[reach.float().argmax(1)], torch.tensor(1e9))
        return salpha_of(z[:, IC])[:, None] * torch.log10(torch.maximum(tq[None], tp[:, None]) / tp[:, None])

    tref = SECTIONS[S]["ref_day"] - T_LOAD

    def incr(z, s, tq):
        """Model settlement increment after the reference time at model times tq (tensor)."""
        tt = torch.cat([torch.tensor([tref], dtype=torch.float32), tq])
        v = at(s, interp_w(tt.numpy())) + creep(z, s, tt)
        return v[:, 1:] - v[:, :1]

    # surrogate error on held-out site cases (settlement increment, mm)
    merr = None
    if a.model_err and a.data:
        d = np.load(a.data)
        lk_te = torch.tensor(d["test_log_k_eff"][:100]); u_te = d["test_u"][:100]
        with torch.no_grad():
            G = m.step_response((lk_te - st["mu"]) / st["sd"], torch.tensor(d["test_drain"][:100]))
            u_hat = superpose(G, torch.tensor(q, dtype=torch.float32).expand(len(lk_te), -1)).numpy()
        sh = 1000 * MV0 * (q[None, :, None, None] * shape[None, None, :, None] - u_hat).sum(2).mean(-1) * cfg.dz
        stt = 1000 * MV0 * (q[None, :, None, None] * shape[None, None, :, None] - u_te).sum(2).mean(-1) * cfg.dz
        ir = int(round(tref / cfg.dt)) - 1
        e = (sh - sh[:, ir:ir + 1]) - (stt - stt[:, ir:ir + 1])
        merr = dict(rmse_mm=float(np.sqrt((e ** 2).mean())),
                    rel_rmse=float(np.sqrt((e ** 2).mean()) / np.abs(stt - stt[:, ir:ir + 1]).mean()), n=100)
        print("surrogate error", merr, flush=True)
    rel = merr["rel_rmse"] if merr else 0.0

    day, s_raw, src, s_ref = load_obs(S)
    y = s_raw - s_ref                                        # observed increments
    t_obs = day - T_LOAD; ta_t = torch.tensor(t_obs, dtype=torch.float32)
    sig_all = np.sqrt(a.sig_meas ** 2 + (rel * y) ** 2)
    pz = load_piezo() if drains else None
    os.makedirs(a.out, exist_ok=True); fr = f"{a.out}/field_results.json"
    rows = json.load(open(fr))["rows"] if os.path.exists(fr) else []
    if a.redo_unconverged and rows:                       # rerun rows that missed R-hat <= 1.05 / ESS >= 200 with longer --iters
        bad = [r for r in rows if not (r["mcmc"].get("rhat_max", 9) <= 1.05 and r["mcmc"].get("ess_min", 0) >= 200)
               and r["mcmc"].get("iters", 0) < a.iters]
        if bad:
            prev = f"{a.out}/field_results_pre_redo.json"
            if not os.path.exists(prev):
                json.dump(json.load(open(fr)), open(prev, "w"), indent=1)
            rows = [r for r in rows if r not in bad]
            print(f"redo: unconverged rows T = {[r['T'] for r in bad]}", flush=True)
    done = {float(r["T"]) for r in rows}
    os.makedirs(f"{a.out}/ckpt", exist_ok=True)
    for T in a.T:
        mk = day <= T
        if mk.sum() < 2 or float(T) in done:
            continue
        row_seed = zlib.crc32(f"haarajoki|{S}|{V}|{float(T):g}".encode()) % 2 ** 31
        rng = np.random.default_rng(row_seed); ck_base = f"{a.out}/ckpt/T{float(T):g}"
        obs = torch.tensor(y[mk], dtype=torch.float32); tc = ta_t[mk]; nc = int(mk.sum())
        Kc = torch.exp(-(tc[:, None] - tc[None, :]).abs() / a.ell)
        D0 = torch.diag(torch.tensor(sig_all[mk] ** 2, dtype=torch.float32)) + a.sig_meas ** 2 * torch.ones(nc, nc)

        def nll_g(z, fwd=forward_g):
            s = fwd(z)[0]
            r_ = incr(z, s, tc) - obs
            Sg = D0[None].expand(z.shape[0], -1, -1)
            if V == "white":
                Sg = Sg + (sd_of(z[:, -1]) ** 2)[:, None, None] * torch.eye(nc)[None]
            elif V in ("gp", "creep_gp"):
                Sg = Sg + (sd_of(z[:, -1]) ** 2)[:, None, None] * Kc[None]
            L = torch.linalg.cholesky(Sg)
            w = torch.cholesky_solve(r_[..., None], L)[..., 0]
            return 0.5 * (r_ * w).sum(1) + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)

        def nll(z):
            with torch.no_grad():
                return torch.cat([nll_g(z[i:i + 256]) for i in range(0, z.shape[0], 256)])

        C = a.chains; t0 = time.time()
        from mcmc import blocked_pcn, rhat_ess, save_atomic
        if os.path.exists(ck_base + ".map.pt"):
            M = torch.load(ck_base + ".map.pt", weights_only=False); zm, Jm = M["zm"], M["Jm"]; t0 -= M["map_seconds"]
        else:
            torch.manual_seed(row_seed)
            x = torch.randn(C, nz_).requires_grad_(True); opt = torch.optim.Adam([x], lr=0.05)
            for _ in range(a.map_steps):
                o = nll_g(x) + 0.5 * (x ** 2).sum(1); opt.zero_grad(); o.sum().backward(); opt.step()
            with torch.no_grad():
                o = nll_g(x) + 0.5 * (x ** 2).sum(1)
            zm = x[o.argmin()].detach().clone()
            sgc = torch.tensor(sig_all[mk], dtype=torch.float32)
            Jm = torch.autograd.functional.jacobian(lambda v: (incr(v[None], forward_g(v[None])[0], tc) / sgc)[0], zm).double()
            save_atomic(dict(zm=zm, Jm=Jm, map_seconds=time.time() - t0), ck_base + ".map.pt")
        Hn = (Jm.T @ Jm).numpy(); Hn[np.arange(nk, nz_), np.arange(nk, nz_)] += 1e3
        ev, Vv = np.linalg.eigh(Hn); oo = np.argsort(ev)[::-1]; ev, Vv = ev[oo], Vv[:, oo]
        rr = max(int((ev > a.eig_min).sum()), nz_ - nk)
        Lap = np.linalg.cholesky(np.linalg.inv(Jm.T.numpy() @ Jm.numpy() + np.eye(nz_)))
        z0 = torch.tensor(zm.numpy()[None] + 1.5 * np.random.default_rng(1).standard_normal((C, nz_)) @ Lap.T, dtype=torch.float32)
        out = blocked_pcn(nll, z0, Vv[:, :rr], Vv[:, rr:], a.iters, a.burn, thin=a.thin, seed=row_seed,
                          ckpt_path=ck_base + ".chain.pt", ckpt_every=a.ckpt_every)
        if out.get("resumed_at") is not None:
            t0 = time.time() - out["elapsed"]
        ch = out["chains"]; post = ch.reshape(-1, nz_)
        s_post, lk_post, ru_post = forward(post, piezo=True)
        s_mod = incr(post, s_post, ta_t).numpy().astype(np.float64)
        sfin = s_mod[:, -1].reshape(ch.shape[0], C)
        dz = [rhat_ess(ch[:, :, j].numpy()) for j in range(nz_)]; rf = rhat_ess(sfin)
        diag = dict(sampler="blocked", r=rr, seed=row_seed, acc_r=out["acc_r"], acc_c=out["acc_c"], chains=C, iters=a.iters,
                    burn=a.burn, rhat_max=float(max(v[0] for v in dz + [rf])), ess_min=float(min(v[1] for v in dz + [rf])),
                    rhat_final=rf[0], ess_final=rf[1], rhat_params=[dz[j][0] for j in range(nk, nz_)],
                    ess_params=[dz[j][1] for j in range(nk, nz_)])
        # posterior predictive of the readings: shared part (GP discrepancy + common reference error) conditioned on the
        # calibration residuals, plus independent noise (measurement, surrogate, white discrepancy)
        ta = t_obs.astype(np.float64); Ka = np.exp(-np.abs(ta[:, None] - ta[None, :]) / a.ell); n_all = len(ta)
        ic = np.nonzero(mk)[0]; par = None
        sdv = sd_of(post[:, -1]).numpy().astype(np.float64) if V in ("white", "gp", "creep_gp") else np.zeros(len(post))
        if V in ("white", "gp", "creep_gp"):
            par = [float(v) for v in np.percentile(sdv, [5, 50, 95])]
        elif V == "creep":
            par = [float(v) for v in np.percentile(salpha_of(post[:, IC]).numpy(), [5, 50, 95])]
        pred = np.empty_like(s_mod)
        for j in range(len(post)):
            v2 = sdv[j] ** 2
            R = a.sig_meas ** 2 * np.ones((n_all, n_all)) + (v2 * Ka if V in ("gp", "creep_gp") else 0.0)
            dn = sig_all ** 2 + (v2 if V == "white" else 0.0)
            Kcc = R[np.ix_(ic, ic)] + np.diag(dn[ic]); Kac = R[:, ic]
            A = np.linalg.solve(Kcc, Kac.T).T
            mu = A @ (y[ic] - s_mod[j, ic]); cov = R - A @ Kac.T
            cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(n_all)
            pred[j] = s_mod[j] + mu + np.linalg.cholesky(cov) @ rng.standard_normal(n_all) + rng.standard_normal(n_all) * np.sqrt(dn)
        lo, md, hi = np.percentile(pred, [5, 50, 95], axis=0); q25, q75 = np.percentile(pred, [25, 75], axis=0)
        f = ~mk
        fa, ca = asaoka_curve(day, y, T, day[f]); fh, ch_ = hyperbolic_curve(day, y, T, day[f], SECTIONS[S]["ref_day"], 0.0)
        r = dict(mcmc=diag, section=S, T=float(T), discrepancy=V, n_used=int(mk.sum()), n_forecast=int(f.sum()),
                 seconds=time.time() - t0, extra_param_post=par,
                 extra_param_name={"white": "sigma_d_mm", "gp": "sigma_d_mm", "creep_gp": "sigma_d_mm", "creep": "S_alpha_mm_per_log_cycle"}.get(V),
                 salpha_post=([float(v) for v in np.percentile(salpha_of(post[:, IC]).numpy(), [5, 50, 95])] if V == "creep_gp" else None),
                 cover90_forecast=float(np.mean((lo[f] <= y[f]) & (y[f] <= hi[f]))) if f.any() else None,
                 cover50_forecast=float(np.mean((q25[f] <= y[f]) & (y[f] <= q75[f]))) if f.any() else None,
                 width90_forecast_mm=float(np.mean(hi[f] - lo[f])) if f.any() else None,
                 mae_forecast_mm=float(np.mean(np.abs(md[f] - y[f]))) if f.any() else None,
                 bias_forecast_mm=float(np.mean(md[f] - y[f])) if f.any() else None,
                 final_obs_mm=float(y[-1]), final_day=float(day[-1]), final_post_mm=[float(lo[-1]), float(md[-1]), float(hi[-1])],
                 asaoka_ultimate_mm=fa, asaoka_mae_forecast_mm=(float(np.mean(np.abs(ca - y[f]))) if ca is not None else None),
                 asaoka_final_mm=(float(ca[-1]) if ca is not None else None),
                 hyperbolic_ultimate_mm=fh, hyperbolic_mae_forecast_mm=(float(np.mean(np.abs(ch_ - y[f]))) if ch_ is not None else None),
                 hyperbolic_final_mm=(float(ch_[-1]) if ch_ is not None else None),
                 sr_post=([float(v) for v in np.percentile(sr_of(post[:, nk]).numpy(), [5, 50, 95])] if drains else None),
                 mv_post=[float(v) for v in np.percentile((MV0 * torch.exp(MV_SIG * post[:, IMV])).numpy(), [5, 50, 95])],
                 kv_geo_mean_post_m_per_yr=[float(v) for v in np.percentile((torch.exp(lk_post.mean((1, 2))) * 365.25).numpy(), [5, 50, 95])],
                 band_day=day.tolist(), band=[lo.tolist(), md.tolist(), hi.tolist()], obs=y.tolist(), obs_src=src,
                 ref_day=SECTIONS[S]["ref_day"], ref_obs_mm=s_ref,
                 model_band=[v.tolist() for v in np.percentile(s_mod, [5, 50, 95], axis=0)])
        if pz is not None:                                    # r_u decision test at the 7.2 m gauge (item 14)
            td = float(T) + a.lead
            if td <= pz[-1, 0]:
                ru_meas = (float(np.interp(td, pz[:, 0], pz[:, 1])) - pz[0, 1]) / (Q_FILL * float(osterberg_shape(PIEZO_DEPTH)))
                rp = ru_post.numpy(); tdm = td - T_LOAD
                i, w = interp_w(np.array([tdm]))
                ru_td = (np.concatenate([np.ones((len(rp), 1)), rp], 1)[:, int(i[0])] * (1 - float(w[0]))
                         + np.concatenate([np.ones((len(rp), 1)), rp], 1)[:, int(i[0]) + 1] * float(w[0]))
                r["ru_test"] = dict(t_decide_day=td, ru_measured=ru_meas, ru_post_pct=[float(v) for v in np.percentile(ru_td, [5, 25, 50, 75, 95])],
                                    P_safe={str(t): float((ru_td < t).mean()) for t in (0.1, 0.2, 0.3)},
                                    truly_safe={str(t): bool(ru_meas < t) for t in (0.1, 0.2, 0.3)},
                                    call_safe={str(t): bool((ru_td < t).mean() > 0.95) for t in (0.1, 0.2, 0.3)})
            else:
                r["ru_test"] = dict(t_decide_day=td, note=f"after the last 7.2 m reading (day {pz[-1, 0]:.0f})")
        rows.append(r)
        print(f"[{S}/{V}] T={T:>5}: cover90 {r['cover90_forecast']}, MAE {r['mae_forecast_mm']}, bias {r['bias_forecast_mm']}, "
              f"final obs {r['final_obs_mm']:.0f} post {np.round(r['final_post_mm'])} Asaoka {r['asaoka_final_mm']} hyp {r['hyperbolic_final_mm']} "
              f"extra {par} Rhat {diag['rhat_max']:.2f} ESS {diag['ess_min']:.0f} ru {r.get('ru_test')} ({r['seconds']:.0f}s)", flush=True)
        json.dump(dict(rows=rows, model_err=merr, args=vars(a)), open(fr + ".tmp", "w"), indent=1)
        os.replace(fr + ".tmp", fr)
        for f_ in (ck_base + ".map.pt", ck_base + ".chain.pt"):
            if os.path.exists(f_):
                os.remove(f_)
    json.dump(dict(rows=[{k: v for k, v in r.items() if k not in ("band", "model_band", "band_day", "obs", "obs_src")} for r in rows],
                   model_err=merr), open(f"{a.out}/field_summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data"); p.add_argument("--section", choices=list(SECTIONS), required=True)
    p.add_argument("--n_train", type=int, default=1000); p.add_argument("--n_test", type=int, default=100)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--out", required=True)
    p = sub.add_parser("obs"); p.add_argument("--section", choices=list(SECTIONS), required=True)
    p = sub.add_parser("analyse"); p.add_argument("--section", choices=list(SECTIONS), required=True)
    p.add_argument("--model", required=True); p.add_argument("--data", default="")
    p.add_argument("--T", type=float, nargs="+", default=[120, 385, 753]); p.add_argument("--lead", type=float, default=30.0)
    p.add_argument("--chains", type=int, default=16); p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--burn", type=int, default=1000); p.add_argument("--thin", type=int, default=10)
    p.add_argument("--sig_meas", type=float, default=5.0); p.add_argument("--model_err", action="store_true")
    p.add_argument("--discrepancy", choices=["none", "white", "gp", "creep", "creep_gp"], default="none")
    p.add_argument("--salpha_median", type=float, default=314.0, help="item 16: C_alpha_eps (1-2 %%) x 22.2 m, geometric mean")
    p.add_argument("--salpha_logsd", type=float, default=1.0)
    p.add_argument("--ell", type=float, default=100.0); p.add_argument("--sd_median", type=float, default=10.0)
    p.add_argument("--sd_logsd", type=float, default=1.0); p.add_argument("--threads", type=int, default=0)
    p.add_argument("--map_steps", type=int, default=200); p.add_argument("--eig_min", type=float, default=1.0)
    p.add_argument("--ckpt_every", type=float, default=60.0); p.add_argument("--out", required=True)
    p.add_argument("--redo_unconverged", action="store_true", help="rerun rows with R-hat > 1.05 or ESS < 200 (longer --iters)")
    a = ap.parse_args()
    if a.cmd == "obs":
        d, s, src, ref = load_obs(a.section)
        print(json.dumps(dict(ref_day=SECTIONS[a.section]["ref_day"], ref_mm=ref, day=d.tolist(), s=s.tolist(), src=src), indent=0))
        return
    {"data": cmd_data, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
