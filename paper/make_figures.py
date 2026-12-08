"""Build every paper figure that does not need a trained model, plus result figures when runs exist.

Run from the project root:
    python paper/make_figures.py                      # solver-only figures (numpy/scipy/matplotlib)
    python paper/make_figures.py --runs code/runs     # also copy/redraw result figures from training runs

Writes PNG/PDF files into paper/figures/ with the names main.tex expects.
"""
import argparse, glob, json, os, shutil, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from config import Config                      # noqa: E402
from fields import KLField, sample_case        # noqa: E402
from solver import solve, settlement           # noqa: E402
from nl_solver import solve_nl, initial_state  # noqa: E402

FIG = os.path.join(HERE, "figures")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200})


def save(name):
    plt.savefig(os.path.join(FIG, name + ".pdf"), dpi=600); plt.savefig(os.path.join(FIG, name + ".png")); plt.close()


def fig_problem_setup(cfg, kl):
    """Fig. 1: three random inputs (k field + drains) and their load histories."""
    rng = np.random.default_rng(7)
    cases = [sample_case(cfg, kl, rng) for _ in range(3)]
    fig = plt.figure(figsize=(7.2, 4.8), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
    ext = [0, cfg.width, cfg.depth, 0]
    vmin = min(c["log_k_eff"].min() for c in cases); vmax = max(c["log_k_eff"].max() for c in cases)
    for i, c in enumerate(cases):
        ax = fig.add_subplot(gs[0, i])
        k = np.log10(np.exp(c["log_k_eff"]) / 86400.0)
        im = ax.imshow(k, extent=ext, aspect="auto", cmap="viridis",
                       vmin=np.log10(np.exp(vmin) / 86400), vmax=np.log10(np.exp(vmax) / 86400))
        ax.contour(np.linspace(0, cfg.width, cfg.nx), np.linspace(0, cfg.depth, cfg.nz), c["drain"].astype(float),
                   levels=[0.5], colors="w", linewidths=0.8)
        ax.set_title(f"Case {i+1}\nspacing {c['spacing']:.1f} m, drain length {c['depth_frac']:.2f} H", fontsize=8)
        ax.set_xlabel("x (m)")
        if i == 0:
            ax.set_ylabel("depth z (m)")
    cb = fig.colorbar(im, ax=fig.axes[:3], shrink=0.9, location="right")
    cb.set_label("log10 k (m/s)")
    ax = fig.add_subplot(gs[1, :])
    for i, c in enumerate(cases):
        ax.plot(cfg.times, c["q"], label=f"Case {i+1}")
    ax.set_xlabel("time (days)"); ax.set_ylabel("embankment load q (kPa)"); ax.legend(frameon=False, ncol=3)
    save("fig1_problem_setup")


def fig_verification(cfg, kl):
    """Fig. 2: (a) linear FV solver vs Terzaghi; (b) nonlinear solver: settlement history + final value."""
    from math import pi
    rng = np.random.default_rng(0); base = sample_case(cfg, kl, rng)
    c = dict(base)
    c["log_k_eff"] = np.full((cfg.nz, cfg.nx), cfg.log_k_mean + np.log(20))
    c["drain"] = np.zeros_like(base["drain"]); c["q"] = np.full(cfg.nt, 100.0)
    u = solve(cfg, c)
    cv = np.exp(c["log_k_eff"][0, 0]) / (cfg.mv * cfg.gamma_w)
    Tv = cv * cfg.times / cfg.depth ** 2
    U_fv = 1 - u.mean(axis=(1, 2)) / 100.0
    T = np.linspace(1e-4, Tv.max(), 300)
    M = lambda m: pi / 2 * (2 * m + 1)
    U_an = 1 - sum(2 / M(m) ** 2 * np.exp(-M(m) ** 2 * T) for m in range(100))
    U_an_pts = 1 - sum(2 / M(m) ** 2 * np.exp(-M(m) ** 2 * Tv) for m in range(100))

    cfg2 = Config(t_end=3.0e5)
    c2 = dict(base); c2["q"] = np.full(cfg2.nt, 80.0); c2["drain"] = np.zeros_like(base["drain"]); c2["Cc"] = 1.0
    _, S2 = solve_nl(cfg2, c2)
    s0, e0, hs = initial_state(cfg2, 1.0)
    s_an = 1000 * (cfg2.dz / (1 + e0[:, 0]) * 1.0 * np.log10((s0[:, 0] + 80) / s0[:, 0])).sum()

    c3 = dict(base); c3["Cc"] = 1.0
    _, S3 = solve_nl(cfg, c3)
    u_lin = solve(cfg, base)
    s_lin = settlement(cfg, u_lin, base["q"])

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(T, U_an, "k-", lw=1, label="Terzaghi (analytical)")
    ax[0].plot(Tv, U_fv, "o", ms=3, mfc="none", color="C0", label="Finite-volume solver")
    ax[0].set_xlabel("time factor $T_v$"); ax[0].set_ylabel("average degree of consolidation $U$")
    ax[0].legend(frameon=False); ax[0].set_title(f"(a) Terzaghi check, max error in $U$ = {np.abs(U_fv-U_an_pts).max():.3f}", fontsize=8)
    ax[1].plot(cfg.times, S3[:, cfg.nx // 2], "C1", label="Nonlinear large-strain ($C_c$ = 1.0)")
    ax[1].plot(cfg.times, s_lin[:, cfg.nx // 2], "C0--", label="Linear small-strain ($m_v$ const.)")
    ax[1].invert_yaxis(); ax[1].set_xlabel("time (days)"); ax[1].set_ylabel("centre settlement (mm)")
    ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_title("(b) staged case, nonlinear vs linear model", fontsize=8)
    ax[1].text(0.98, 0.55, f"Long-term check (80 kPa):\nsolver {S2[-1].mean():.1f} mm\nanalytical {s_an:.1f} mm",
               transform=ax[1].transAxes, ha="right", fontsize=7)
    plt.tight_layout(); save("fig2_solver_verification")
    return dict(terzaghi_max_abs_err=float(np.abs(U_fv - U_an_pts).max()),
                nl_final_fv_mm=float(S2[-1].mean()), nl_final_analytical_mm=float(s_an))


def fig_sweep(runs):
    """Error vs number of labelled training cases (log-log)."""
    pts = {"PI-FNO (load as channels)": [], "PI Duhamel operator": []}
    for n in (100, 250, 500, 1000, 2000):
        p = os.path.join(runs, "sweep", f"pifno_n{n}", "staged.json")
        if os.path.exists(p):
            pts["PI-FNO (load as channels)"].append((n, json.load(open(p))["rel_l2_mean"]))
        p = os.path.join(runs, "sweep", f"st2d_n{n}", "results.json")
        if os.path.exists(p):
            pts["PI Duhamel operator"].append((n, json.load(open(p))["staged_test"]["spacetime"]["rel_l2_mean"]))
    if not any(pts.values()):
        print("missing sweep"); return
    plt.figure(figsize=(3.6, 2.8))
    for (k, v), mk in zip(pts.items(), ["s-", "o-"]):
        if v:
            n, e = zip(*v); plt.loglog(n, e, mk, ms=4, label=k)
    plt.xlabel("training cases"); plt.ylabel("test relative $L_2$ of $u$"); plt.legend(frameon=False, fontsize=7)
    plt.grid(True, which="both", lw=0.3, alpha=0.5); save("fig4_size_sweep")


def fig_rebound(runs, cfg):
    """Settlement histories of one test case: solver vs baseline FNO vs Duhamel operator."""
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "code"))
    from fno3d import load_surrogate
    data = os.path.join(runs, "..", "data", "consol.npz")
    need = [os.path.join(runs, r, "model.pt") for r in ("pifno_full", "st2d_full")]
    if not (os.path.exists(data) and all(map(os.path.exists, need))):
        print("missing rebound inputs"); return
    d = np.load(data)
    T = lambda k, i, dt=torch.float32: torch.tensor(d[f"test_{k}"][i:i + 1], dtype=dt)
    # case with the most load stages among the first 20 (most load steps -> clearest comparison)
    nst = [(np.diff(d["test_q"][i]) > 1e-6).sum() for i in range(20)]
    i = int(np.argmax(nst)); c = cfg.nx // 2
    s = lambda u: 1000 * cfg.mv * (d["test_q"][i][:, None, None] - u).sum(1) * cfg.dz
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(cfg.times, d["test_q"][i], "k"); ax[0].set_xlabel("time (days)"); ax[0].set_ylabel("load q (kPa)")
    ax[0].set_title(f"(a) staged load, test case {i}", fontsize=8)
    ax[1].plot(cfg.times, s(d["test_u"][i])[:, c], "k-", lw=1.5, label="FV solver")
    for r, st, lab in [("pifno_full", "C3--", "PI-FNO, load as channels"), ("st2d_full", "C0:", "PI Duhamel operator")]:
        with torch.no_grad():
            u = load_surrogate(os.path.join(runs, r, "model.pt"))(T("log_k_eff", i), T("drain", i, torch.bool), T("q", i))[0].numpy()
        ax[1].plot(cfg.times, s(u)[:, c], st, label=lab)
    ax[1].invert_yaxis(); ax[1].set_xlabel("time (days)"); ax[1].set_ylabel("centre settlement (mm)")
    ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) settlement at the centre", fontsize=8)
    plt.tight_layout(); save("fig3_rebound_example")


def fig_calibration(runs):
    for tag in ("calib_targeted_merr", "calib_targeted", "calib"):
        files = sorted(glob.glob(os.path.join(runs, tag, "site_*.json")))
        if files:
            break
    else:
        print("missing calibration"); return
    R = [json.load(open(f)) for f in files]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    t = np.array([r["settle_final_true_mm"] for r in R]); p = np.array([r["settle_final_post_mm"] for r in R])
    inside = (p[:, 0] <= t) & (t <= p[:, 2])
    for ok, col in [(True, "C0"), (False, "C3")]:
        m = inside == ok
        ax[0].errorbar(t[m], p[m, 1], yerr=[p[m, 1] - p[m, 0], p[m, 2] - p[m, 1]], fmt="o", ms=3, color=col, lw=0.8,
                       label="truth inside 90% interval" if ok else "truth outside")
    lo, hi = t.min() * 0.95, t.max() * 1.05
    ax[0].plot([lo, hi], [lo, hi], "k-", lw=0.6); ax[0].set_xlabel("true final settlement (mm)")
    ax[0].set_ylabel("posterior median, 5-95% (mm)"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title(f"(a) {len(R)} synthetic sites", fontsize=8)
    ru = np.array([r["ru_true"] for r in R])
    thrs = [("0.3", "o")] if tag.startswith("calib_targeted") else [("0.1", "s"), ("0.2", "^"), ("0.3", "o")]
    for thr, mk in thrs:
        ps = np.array([r["P_safe_post_by_thr"][thr] for r in R])
        ax[1].scatter(ru, ps, s=12, marker=mk, label=f"$r_{{u,allow}}$ = {thr}")
        ax[1].axvline(float(thr), color="0.6", lw=0.5)
    ax[1].axhline(0.95, color="k", lw=0.6, ls="--")
    ax[1].set_xlabel(r"true $\bar r_u$ at the decision day" if tag.startswith("calib_targeted") else r"true $\bar r_u$ at day 180"); ax[1].set_ylabel(r"posterior $P(\bar r_u < r_{u,allow})$")
    ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) stage-placement decision", fontsize=8)
    plt.tight_layout(); save("fig7_calibration")


def fig_nl_inverse(runs):
    files = sorted(glob.glob(os.path.join(runs, "inverse_nl", "site_*.json")))
    if not files:
        print("missing inverse_nl"); return
    R = [json.load(open(f)) for f in files]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, (key, tru, lab) in enumerate([("Cc_post", "Cc_true", "$C_c$"), ("settle_final_post_mm", "settle_final_true_mm", "final settlement (mm)")]):
        t = np.array([r[tru] for r in R]); p = np.array([r[key] for r in R])
        ax[k].errorbar(t, p[:, 1], yerr=[p[:, 1] - p[:, 0], p[:, 2] - p[:, 1]], fmt="o", ms=3, lw=0.8)
        lo, hi = min(t.min(), p[:, 0].min()), max(t.max(), p[:, 2].max())
        ax[k].plot([lo, hi], [lo, hi], "k-", lw=0.6); ax[k].set_xlabel("true " + lab); ax[k].set_ylabel("posterior median, 5-95%")
        ax[k].set_title(f"({'ab'[k]}) {lab}", fontsize=8)
    plt.tight_layout(); save("fig8_nl_inverse")


def fig_field(runs, plates=("SP8", "SP7", "SP9", "SP22"), T=10.0):
    V = [("none", "no discrepancy", "0.55"), ("white", "white noise", "C2"), ("gp", "GP discrepancy", "C0"), ("creep", "secondary compression", "C1")]
    res = {}
    for v, _, _ in V:
        p = os.path.join(runs, f"field_{v}", "field_results.json")
        if os.path.exists(p):
            res[v] = {(r["plate"], r["T"]): r for r in json.load(open(p))["rows"]}
    if not res:
        print("missing field results"); return
    fig, ax = plt.subplots(len(plates), len(res), figsize=(1.9 * len(res) + 0.6, 1.75 * len(plates)), sharex=True, squeeze=False)
    for j, (v, lab, col) in enumerate([x for x in V if x[0] in res]):
        for i, pl in enumerate(plates):
            r = res[v].get((pl, T)); a_ = ax[i, j]
            if r is None:
                a_.axis("off"); continue
            t = np.array(r["band_t"]) - 11.0; lo, md, hi = map(np.array, r["band"]); obs = np.array(r["obs"])
            a_.fill_between(t, lo, hi, color=col, alpha=0.3, lw=0); a_.plot(t, md, color=col, lw=1)
            used = t <= T
            a_.plot(t[used], obs[used], "k.", ms=2.5); a_.plot(t[~used], obs[~used], "o", mfc="none", mec="r", ms=2.5)
            a_.axvline(T, color="r", lw=0.6); a_.invert_yaxis()
            a_.text(0.97, 0.05, f"cov90 {100*r['cover90_forecast']:.0f}%\nMAE {r['mae_forecast_mm']:.0f} mm", transform=a_.transAxes,
                    ha="right", va="bottom", fontsize=6)
            if i == 0:
                a_.set_title(lab, fontsize=8)
            if j == 0:
                a_.set_ylabel(f"{pl}\nsettlement (mm)", fontsize=7)
            if i == len(plates) - 1:
                a_.set_xlabel("days after fill", fontsize=7)
            a_.tick_params(labelsize=6)
    plt.tight_layout(); save("fig9_field_forecasts")


def fig_haarajoki(runs):
    """Haarajoki: forecast bands at each cut-off T, PVD (top) and no drains (bottom); secondary compression + GP and no discrepancy."""
    V = [("none", "no discrepancy", "0.45"), ("creep_gp", "secondary compression + GP", "C0")]
    secs = [("pvd", "PVD section"), ("nodrain", "No-drain section")]; Ts = [120.0, 385.0, 753.0]
    res = {}
    for sec, _ in secs:
        for v, _, _ in V:
            p = os.path.join(runs, f"field_haarajoki_{sec}_{v}", "field_results.json")
            if os.path.exists(p):
                res[(sec, v)] = {r["T"]: r for r in json.load(open(p))["rows"]}
    if not res:
        print("missing Haarajoki results"); return
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey="row")
    for i, (sec, sl) in enumerate(secs):
        for j, T in enumerate(Ts):
            a_ = ax[i, j]; drawn = None
            for v, lab, col in V:
                r = res.get((sec, v), {}).get(T)
                if r is None:
                    continue
                d = np.array(r["band_day"]); lo, md, hi = map(np.array, r["band"])
                a_.fill_between(d, lo, hi, color=col, alpha=0.25 if v == "creep_gp" else 0.35, lw=0, label=f"{lab} (90%)")
                a_.plot(d, md, color=col, lw=1, ls="-" if v == "creep_gp" else "--")
                drawn = r
            if drawn is None:
                a_.text(0.5, 0.5, "fewer than two readings\nafter the reference date", ha="center", va="center",
                        transform=a_.transAxes, fontsize=7, color="0.4")
            else:
                d = np.array(drawn["band_day"]); obs = np.array(drawn["obs"]); used = d <= T
                a_.plot(d[used], obs[used], "k.", ms=4, label="readings used")
                a_.plot(d[~used], obs[~used], "o", mfc="none", mec="r", ms=3.5, label="later readings")
                a_.axvline(T, color="r", lw=0.6)
            a_.invert_yaxis() if j == 0 else None
            if i == 0:
                a_.set_title(f"T = {T:.0f} days", fontsize=8)
            if j == 0:
                a_.set_ylabel(f"{sl}\nsettlement after reference (mm)", fontsize=7)
            if i == 1:
                a_.set_xlabel("days from 1.8.1997", fontsize=7)
            a_.tick_params(labelsize=6)
    h, l = ax[0, 2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
    plt.tight_layout(rect=(0, 0.05, 1, 1)); save("fig_haarajoki_forecasts")


def figs_from_runs(runs):
    """Copy result figures produced by run_mac.sh into paper/figures under the names main.tex uses."""
    pairs = {
        "inverse_case0/settlement_forecast.png": "fig5_settlement_forecast.png",
        "inverse_case0/posterior_field.png": "fig6_posterior_field.png",
        "eval/learning_curves.png": "figS1_learning_curves.png",
    }
    for src, dst in pairs.items():
        p = os.path.join(runs, src)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(FIG, dst)); print("copied", src, "->", dst)
        else:
            print("missing (run run_mac.sh first):", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="")
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    cfg = Config(); kl = KLField(cfg)
    fig_problem_setup(cfg, kl)
    info = fig_verification(cfg, kl)
    json.dump(info, open(os.path.join(FIG, "verification_numbers.json"), "w"), indent=1)
    print(info)
    if a.runs:
        figs_from_runs(a.runs)
        fig_sweep(a.runs); fig_calibration(a.runs); fig_nl_inverse(a.runs); fig_field(a.runs); fig_haarajoki(a.runs)
        try:
            fig_rebound(a.runs, cfg)
        except Exception as e:                       # noqa: BLE001
            print("rebound figure failed:", e)
