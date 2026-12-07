"""Write paper/results_tables.tex (tables + number macros) from the JSON outputs in code/runs.

    python paper/fill_results.py --runs code/runs

Every number in the tables and every \\R... macro used in the text comes from a results file;
missing runs are left out and listed in a LaTeX comment, never filled in by hand. Also writes
paper/results_summary.json with the same numbers for RESULTS_LOG.md.
"""
import argparse, json, os, datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


def pct(x, nd=1):
    return "--" if x is None else f"{100*x:.{nd}f}\\%"


class Out:
    def __init__(self):
        self.lines, self.macros, self.summary, self.missing, self.tables = [], [], {}, [], {}

    def macro(self, name, value, key=None):
        line = f"\\newcommand{{\\R{name}}}{{{value}}}"
        prefix = f"\\newcommand{{\\R{name}}}{{"
        for i, m in enumerate(self.macros):              # same macro set twice (e.g. once per design): keep one definition
            if m.startswith(prefix):
                if m != line:
                    self.missing.append(f"macro {name} redefined with a different value")
                self.macros[i] = line; break
        else:
            self.macros.append(line)
        self.summary[name] = value if key is None else key


def table(o, label, caption, colspec, header, rows, note=None):
    start = len(o.lines)
    o.lines += ["\\begin{table}[t]\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}\\small",
                "\\begin{adjustbox}{max width=\\textwidth}",
                f"\\begin{{tabular}}{{{colspec}}}\\toprule", header + " \\\\ \\midrule", *rows, "\\bottomrule\\end{tabular}", "\\end{adjustbox}"]
    if note:
        o.lines.append(f"\\par\\smallskip\\footnotesize {note}")
    o.lines += ["\\end{table}", ""]
    o.tables[label] = o.lines[start:]


NAMES = {"fno_full": "FNO, load as channels", "pifno_full": "PI-FNO, load as channels",
         "deeponet_full": "DeepONet", "unet_full": "U-Net", "st2d_full": "PI Duhamel operator (2-D backbone)",
         "st3d_full": "PI Duhamel operator (3-D FNO)", "pifno_100": "PI-FNO, load as channels",
         "st2d_100": "PI Duhamel operator (2-D backbone)", "st3d_100": "PI Duhamel operator (3-D FNO)",
         "fno_100": "FNO, load as channels (no physics)", "pifno_100_l1": "PI-FNO, $\\lambda=1$",
         "st2d_100_nophys": "Duhamel operator (2-D, no physics)", "st2d_100_l1": "PI Duhamel operator (2-D, $\\lambda=1$)"}


def forward_tables(o, R):
    ood = jload(os.path.join(R, "ood", "ood_metrics.json")) or {}
    rows = []
    for grp, runs, lab in [("full", ["fno_full", "pifno_full", "deeponet_full", "unet_full", "st2d_full", "st3d_full"], "2000"),
                           ("100", ["fno_100", "pifno_100", "pifno_100_l1", "st2d_100_nophys", "st2d_100", "st2d_100_l1", "st3d_100"], "100")]:
        for r in runs:
            m = ood.get(r, {}).get("in_distribution")
            if m is None:
                st = jload(os.path.join(R, r, "results.json"))
                m = st and (st.get("staged_test", {}).get("spacetime") or next(iter(st.get("staged_test", {}).values()), None))
            if m is None:
                if r != "st3d_full" and r != "st3d_100":
                    o.missing.append(r)
                continue
            rows.append(f"{NAMES[r]} & {lab} & {f(m['rel_l2_mean'])} & {f(m['rel_l2_p95'])} & {f(m['settle_all_mae_mm'],1)} & "
                        f"{f(m['U_mae'])} & {pct(m['rebound_frac'])} \\\\")
            o.summary[f"fwd_{r}"] = m
        if grp == "full":
            rows.append("\\midrule")
    table(o, "tab:forward", "Forward accuracy on 200 staged-load test cases (linear problem). Labels = number of training cases with "
          "solver labels (all 2000 cases feed the physics loss). Rel.\\ $L_2$: mean and 95th percentile over test cases. "
          "Rebound = fraction of time steps at which predicted settlement decreases by more than 1~mm; the reference solver never rebounds.",
          "lrrrrrr", "Model & Labels & Rel.\\ $L_2$ & $L_2$ p95 & Settl.\\ MAE (mm) & $\\bar U$ MAE & Rebound", rows)
    s = o.summary
    best = "st3d_full" if "fwd_st3d_full" in s else "st2d_full"
    if f"fwd_{best}" in s:
        o.macro("DuhRelL", f(s[f"fwd_{best}"]["rel_l2_mean"])); o.macro("DuhSettl", f(s[f"fwd_{best}"]["settle_all_mae_mm"], 1))
        o.macro("DuhRebound", pct(s[f"fwd_{best}"]["rebound_frac"]))
    for r, nm in [("fno_full", "FNO"), ("pifno_full", "PIFNO"), ("deeponet_full", "DON"), ("unet_full", "UNet"),
                  ("pifno_100", "PIFNOh"), ("st2d_100", "DuhH"), ("st2d_full", "DuhTwo"),
                  ("fno_100", "FNOh"), ("pifno_100_l1", "PIFNOhL"), ("st2d_100_nophys", "DuhHnp"), ("st2d_100_l1", "DuhHL")]:
        if f"fwd_{r}" in s:
            o.macro(f"{nm}RelL", f(s[f"fwd_{r}"]["rel_l2_mean"])); o.macro(f"{nm}Rebound", pct(s[f"fwd_{r}"]["rebound_frac"]))
            o.macro(f"{nm}Settl", f(s[f"fwd_{r}"]["settle_all_mae_mm"], 1))

    # OOD table
    sets = [("in_distribution", "In-dist."), ("spacing", "$s$ 3--4 m"), ("load", "$q$ 100--140 kPa"),
            ("thetav075", "$\\theta_v$ 0.75 m"), ("thetav3", "$\\theta_v$ 3 m")]
    rows = []
    for r in ["fno_full", "pifno_full", "deeponet_full", "unet_full", "st2d_full", "st3d_full"]:
        if r not in ood:
            continue
        cells = []
        for k, _ in sets:
            m = ood[r].get(k)
            cells.append("--" if m is None else f"{m['rel_l2_mean']:.3f} ({100*m['rebound_frac']:.0f})")
        rows.append(f"{NAMES[r]} & " + " & ".join(cells) + " \\\\")
    if rows:
        table(o, "tab:ood", "Out-of-distribution tests without retraining: mean relative $L_2$ error of $u$, with the rebound "
              "percentage in brackets. Training ranges: drain spacing 1.5--3.0~m, load 40--100~kPa, $\\theta_v$ = 1.5~m.",
              "l" + "c" * len(sets), "Model & " + " & ".join(n for _, n in sets), rows)
        o.summary["ood"] = ood
    else:
        o.missing.append("ood")


def sweep(o, R):
    rows = {}
    for n in (100, 250, 500, 1000, 2000):
        for kind, run in [("pifno", f"sweep/pifno_n{n}"), ("duhamel", f"sweep/st2d_n{n}")]:
            p = os.path.join(R, run)
            if kind == "pifno":
                st = jload(os.path.join(p, "staged.json"))
                v = st["rel_l2_mean"] if st else None
            else:
                st = jload(os.path.join(p, "results.json")); v = st["staged_test"]["spacetime"]["rel_l2_mean"] if st else None
            if v is not None:
                rows.setdefault(n, {})[kind] = v
    o.summary["sweep"] = rows
    if not rows:
        o.missing.append("sweep")


def inverse_tables(o, R):
    cases = [(c, r) for c in range(10) if (r := jload(os.path.join(R, f"inverse_case{c}", "inverse_results.json")))]
    if cases:
        rg = lambda v: f"{v[0]:.0f}--{v[2]:.0f}"
        lines = [
            "Prior final settl.\\ 5--95\\% (mm) & " + " & ".join(rg(r["settle_final_prior_mm"]) for _, r in cases) + " \\\\",
            "Posterior final settl.\\ 5--95\\% (mm) & " + " & ".join(rg(r["settle_final_post_mm"]) for _, r in cases) + " \\\\",
            "True final settlement (mm) & " + " & ".join(f"{r['settle_final_true_mm']:.0f}" for _, r in cases) + " \\\\",
            "RMSE $\\ln k$, prior $\\rightarrow$ posterior & " + " & ".join(f"{r['logk_rmse_prior_mean']:.2f} $\\rightarrow$ {r['logk_rmse_post_mean']:.2f}" for _, r in cases) + " \\\\",
            "$P(\\bar r_u<0.3)$, prior $\\rightarrow$ posterior & " + " & ".join(f"{r['P_safe_prior']:.2f} $\\rightarrow$ {r['P_safe_post']:.2f}" for _, r in cases) + " \\\\",
            "True $\\bar r_u$ at decision time & " + " & ".join(f"{r['ru_true']:.2f}" for _, r in cases) + " \\\\",
            "Acceptance / MCMC wall time (s) & " + " & ".join(f"{r['accept_rate']:.2f} / {r['mcmc_seconds']:.0f}" for _, r in cases) + " \\\\"]
        if False:   # 3-site illustration sampled with the superseded pCN sampler; replaced by the calibration study (tab:calib)
          table(o, "tab:inverse", "Bayesian back-analysis of three synthetic embankments with the Duhamel operator (120 days of "
              "monitoring, decision at day 180, allowable mean pore-pressure ratio 0.3). Percentiles are 5th--95th.",
              "l" + "c" * len(cases), "Quantity & " + " & ".join(f"Site {c}" for c, _ in cases), lines)
        inside = sum(r["settle_final_post_mm"][0] <= r["settle_final_true_mm"] <= r["settle_final_post_mm"][2] for _, r in cases)
        o.macro("InvInside", f"{inside} of {len(cases)}")
        r0 = cases[0][1]
        o.macro("InvEvals", f"{r0['n_forward_evals']:,}".replace(",", "{,}"))
        o.macro("InvSec", f"{r0['mcmc_seconds']:.0f}")
        o.summary["inverse_cases"] = {c: r for c, r in cases}
    else:
        o.missing.append("inverse_case*")

    # Calibration (final, 2026-12-07). Fixed design = calibration test (blocked sampler; sites failing R-hat/ESS redone with
    # HMC). Targeted design = decision test (HMC throughout). Coverage counts with exact Clopper-Pearson 95% intervals.
    import glob as _g
    rows, any_ = [], False
    ci = lambda c: f"[{100*c[0]:.0f}--{100*c[1]:.0f}]"
    for tag, nm, k in [("calib", "Fixed (day 120/180)", "Fix"), ("calib_targeted", "Targeted", "Tg")]:
        s = jload(os.path.join(R, tag, "calibration_summary.json"))
        if not s:
            o.missing.append(tag); continue
        any_ = True; o.summary[tag] = s; n = s["n_sites"]
        sites = [jload(x) for x in sorted(_g.glob(os.path.join(R, tag, "site_0[0-9][0-9].json")))]
        conv = sum(r["mcmc"]["rhat_max"] <= 1.05 and r["mcmc"]["ess_min"] >= 200 for r in sites)
        smp = sorted({r["mcmc"]["sampler"] for r in sites})
        kru = sum(r["ru_post_pct"][0] <= r["ru_true"] <= r["ru_post_pct"][4] for r in sites)
        d = s["decision"]["0.3"]
        rows.append(f"{nm} & {'+'.join(smp)} & {s['cover90_settle_k']}/{n} {ci(s['cover90_settle_ci95'])} & {pct(s['cover50_settle'],0)} & "
                    f"{kru}/{n} & {d['n_truly_unsafe']} & {d['false_safe']}/{d['n_truly_unsafe']} {ci(d['false_safe_rate_ci95'])} & "
                    f"{d['false_unsafe']}/{d['n_truly_safe']} {ci(d['false_unsafe_rate_ci95'])} & {d['brier']:.3f} & {conv}/{n} \\\\")
        o.macro(f"CalK{k}", f"{s['cover90_settle_k']}/{n}"); o.macro(f"CalNinety{k}", pct(s["cover90_settle"], 0))
        o.macro(f"CalCIlo{k}", f"{100*s['cover90_settle_ci95'][0]:.0f}"); o.macro(f"CalCIhi{k}", f"{100*s['cover90_settle_ci95'][1]:.0f}")
        o.macro(f"CalFifty{k}", pct(s["cover50_settle"], 0)); o.macro(f"CalRuK{k}", f"{kru}/{n}")
        o.macro(f"CalFS{k}", f"{d['false_safe']}/{d['n_truly_unsafe']}"); o.macro(f"CalFU{k}", f"{d['false_unsafe']}/{d['n_truly_safe']}")
        o.macro(f"CalFShi{k}", f"{100*d['false_safe_rate_ci95'][1]:.0f}")
        o.macro(f"CalUnsafe{k}", str(d["n_truly_unsafe"])); o.macro(f"CalAcc{k}", pct(d["accuracy"], 0))
        o.macro(f"CalConv{k}", f"{conv}/{n}")
        import statistics as _stt
        o.macro(f"CalPhiRatio{k}", f"{_stt.median(r['mcmc']['phi_at_truth'] / (r['mcmc']['n_obs'] / 2) for r in sites):.2f}")
        o.macro(f"CalPriorK{k}", f"{sum(r['settle_final_prior_mm'][0] <= r['settle_final_true_mm'] <= r['settle_final_prior_mm'][2] for r in sites)}/{n}")
        o.macro(f"CalNotConv{k}", ", ".join(str(r["case"]) for r in sites if not (r["mcmc"]["rhat_max"] <= 1.05 and r["mcmc"]["ess_min"] >= 200)))
        o.macro(f"CalWidth{k}", f"{s['mean_width90_post_mm']:.0f}"); o.macro(f"CalWidthPrior{k}", f"{s['mean_width90_prior_mm']:.0f}")
        o.macro(f"CalErr{k}", f"{s['settle_median_abs_err_mm']:.1f}"); o.macro(f"CalErrPrior{k}", f"{s['settle_prior_median_abs_err_mm']:.1f}")
        o.macro("CalN", str(n))
        if k == "Tg":
            o.macro("CalUnsafeM", str(d["n_truly_unsafe"]))          # name kept for the methods text
    des = jload(os.path.join(R, "calib_targeted", "design.json"))
    if des:
        td = [v["t_decide"] for v in des.values()]
        o.macro("CalTdMin", f"{min(td):.0f}"); o.macro("CalTdMax", f"{max(td):.0f}")
    rk = jload(os.path.join(R, "diag_ranks.json"))
    if rk:
        from scipy import stats as _st
        for tag, k in [("calib", "Fix"), ("calib_targeted", "Tg")]:
            x = rk.get(f"runs/{tag}") or rk.get(tag)
            if not x:
                continue
            for q, qq in [("rank_settle", "S"), ("rank_ru", "U")]:
                a_ = [r[q] for r in x["rows"]]
                o.macro(f"Rank{qq}KS{k}", f"{_st.kstest(a_, 'uniform').pvalue:.2f}"); o.macro(f"Rank{qq}Mean{k}", f"{sum(a_)/len(a_):.2f}")
            tails = x["settle"]["below5"] + x["settle"]["above95"]
            o.macro(f"RankTail{k}", str(tails)); o.macro(f"RankTailP{k}", f"{_st.binom.sf(tails - 1, len(x['rows']), 0.1):.3f}")
            o.macro(f"RankMid{k}", str(x["settle"]["in_25_75"]))
        o.summary["diag_ranks"] = {k: {kk: v for kk, v in x.items() if kk != "rows"} for k, x in rk.items()}
    else:
        o.missing.append("diag_ranks")
    me = jload(os.path.join(R, "_superseded_calib_targeted_merr_pcn8x1500", "model_error.json"))   # 100 held-out cases
    if me:
        o.macro("MerrS", f"{me['sig_model_s']:.2f}"); o.macro("MerrU", f"{me['sig_model_u']:.2f}"); o.summary["model_error"] = me
    else:
        o.missing.append("model_error")
    dc = jload(os.path.join(R, "diag_coverage.json"))
    if dc:
        x = next(iter(dc.values()))
        o.macro("SurPredRmse", f"{x['sur_err_rmse_mm']:.2f}"); o.macro("SurPredMax", f"{x['sur_err_maxabs_mm']:.1f}")
    if any_:
        table(o, "tab:calib", "Calibration of the back-analysis over \\Rv{CalN} synthetic sites (Duhamel operator, 2-D backbone, "
              "noise-only likelihood). Settlement coverage = sites whose true final settlement lies in the posterior 90\\% interval, "
              "with exact (Clopper--Pearson) 95\\% intervals in brackets; 50\\% coverage as a fraction. Decision at "
              "$r_{u,\\mathrm{allow}}=0.3$: ``safe'' declared when $P(\\bar r_u < 0.3) > 0.95$. FS = false-safe / truly unsafe "
              "sites; FU = false-unsafe / truly safe sites. Converged = $\\hat R \\le 1.05$ and bulk ESS $\\ge 200$ for every "
              "parameter and prediction, after reruns with longer chains. Fixed design: monitoring to day 120, decision at day 180; "
              "sites that failed the convergence check with the blocked sampler were rerun with HMC. Targeted design: per-site "
              "decision day chosen so the true $\\bar r_u$ lies near the limit, monitoring ending 30 days before it.",
              "llcccccccc", "Design & Sampler & Settl.\\ 90\\% & 50\\% & $\\bar r_u$ 90\\% & Unsafe & FS & FU & Brier & Converged", rows)


def nonlinear(o, R):
    tim = (jload(os.path.join(R, "timing", "timing.json")) or {}).get("models", {})
    rows = []
    for run, name in [("nl_general2d", "Unconstrained (2-D backbone)"), ("nl_mono2d", "Monotone (2-D backbone)"),
                      ("nl_mono3d", "Monotone (3-D FNO)")]:
        r = jload(os.path.join(R, run, "results.json"))
        if r is None:
            if run != "nl_mono3d":
                o.missing.append(run)
            continue
        t = r["test"]; sp = tim.get(run, {}).get("speedup_b8")
        spd = "--" if sp is None else f"{sp:.0f}" + "$\\times$"
        rows.append(f"{name} & {f(t['rel_l2_mean'])} & {f(t['settle_final_mae_mm'],1)} & {f(t['settle_all_mae_mm'],1)} & "
                    f"{pct(t['rebound_frac'])} & {spd} \\\\")
        o.summary[run] = t
        k = {"nl_general2d": "Gen", "nl_mono2d": "Mono", "nl_mono3d": "MonoT"}[run]
        o.macro(f"NL{k}RelL", f(t["rel_l2_mean"])); o.macro(f"NL{k}Final", f(t["settle_final_mae_mm"], 1))
        o.macro(f"NL{k}All", f(t["settle_all_mae_mm"], 1)); o.macro(f"NL{k}Rebound", pct(t["rebound_frac"]))
        o.macro(f"NL{k}FinalPct", f"{100*t['settle_final_mae_mm']/t['settle_final_mean_mm']:.1f}\\%")
        if sp:
            o.macro(f"NL{k}Speed", f"{sp:.0f}")
        o.macro("NLMeanSettl", f"{t['settle_final_mean_mm']:.0f}")
    if rows:
        table(o, "tab:nonlinear", "Nonlinear large-strain problem: surrogate accuracy on 200 test cases and speed-up over the "
              "nonlinear solver (batch of 8 on the faster device, see Table~\\ref{tab:cost}).",
              "lrrrrr", "Operator & Rel.\\ $L_2$ & MAE final (mm) & MAE all $t$ (mm) & Rebound & Speed-up", rows)

    s = jload(os.path.join(R, "inverse_nl", "summary.json"))
    if s:
        o.summary["inverse_nl"] = s
        o.macro("NLInvN", str(s["n_sites"])); o.macro("NLInvCcCov", pct(s["cover90_Cc"], 0))
        o.macro("NLInvSCov", pct(s["cover90_settle"], 0)); o.macro("NLInvSCovF", pct(s["cover50_settle"], 0))
        o.macro("NLInvRuCov", pct(s["cover90_ru"], 0))
        o.macro("NLInvCcErr", f"{s['Cc_median_abs_err']:.3f}"); o.macro("NLInvSErr", f"{s['settle_median_abs_err_mm']:.0f}")
        o.macro("NLInvSErrPrior", f"{s['settle_prior_median_abs_err_mm']:.0f}")
        o.macro("NLInvWidth", f"{s['mean_width90_post_mm']:.0f}"); o.macro("NLInvWidthPrior", f"{s['mean_width90_prior_mm']:.0f}")
        o.macro("NLInvSec", f"{s['mcmc_seconds_mean']:.0f}")
        if s.get("model_err"):
            o.macro("NLMerrS", f"{s['model_err']['sig_model_s']:.0f}")
        sites = [jload(os.path.join(R, "inverse_nl", f"site_{c:03d}.json")) for c in range(s["n_sites"])]
        sites = [x for x in sites if x]
        if sites:
            o.macro("NLInvHours", f"{sites[0]['equivalent_solver_hours']:.1f}")
    else:
        o.missing.append("inverse_nl")


def cost(o, R):
    t = jload(os.path.join(R, "timing", "timing.json"))
    if not t:
        o.missing.append("timing"); return
    o.summary["timing"] = t
    o.macro("SolverLinMs", f"{t['solver_linear_ms']:.1f}"); o.macro("SolverNLMs", f"{t['solver_nl_ms']:.0f}")
    rows = []
    for run, nm in [("pifno_full", "PI-FNO (linear)"), ("st2d_full", "Duhamel, 2-D (linear)"), ("st3d_full", "Duhamel, 3-D (linear)"),
                    ("deeponet_full", "DeepONet (linear)"), ("unet_full", "U-Net (linear)"),
                    ("nl_mono2d", "Monotone, 2-D (nonlinear)"), ("nl_general2d", "General, 2-D (nonlinear)"),
                    ("nl_mono3d", "Monotone, 3-D (nonlinear)")]:
        m = t["models"].get(run)
        if not m:
            continue
        be = m["breakeven_evals"]
        rows.append(f"{nm} & {m['cpu_b1_ms_per_case']:.1f} & {m['best_b8_ms_per_case']:.2f} & {m['speedup_b8']:.1f} & "
                    f"{m['data_cpu_seconds']/60:.0f} & {(m['train_seconds'] or 0)/60:.0f} & "
                    f"{'never' if be is None else f'{be:,.0f}'.replace(',', '{,}')} \\\\")
        k = {"st2d_full": "Duh", "nl_mono2d": "Mono", "pifno_full": "PIFNO", "st3d_full": "DuhT", "nl_mono3d": "MonoT",
             "deeponet_full": "DON", "unet_full": "UNet", "nl_general2d": "Gen"}[run]
        o.macro(f"Speed{k}", f"{m['speedup_b8']:.1f}")
        o.macro(f"BE{k}", "never" if be is None else f"{be:,.0f}".replace(",", "{,}"))
        if be is not None:
            o.macro(f"BEMC{k}", f"{m['breakeven_mcmc_runs_12000']:.2f}")
    table(o, "tab:cost", f"Cost on a MacBook Air (Apple M4, 16 GB), measured on an idle machine. Reference solver per case: "
          f"linear {t['solver_linear_ms']:.1f}~ms, nonlinear {t['solver_nl_ms']:.0f}~ms (one core). Batch 8 = one MCMC iteration with "
          "8 chains, on the faster of CPU and MPS. Break-even = (data generation + training time) / (solver $-$ surrogate time per "
          "evaluation); one back-analysis uses 12{,}000 evaluations.",
          "lrrrrrr", "Surrogate & ms/case (b1) & ms/case (b8) & Speed-up & Data (min) & Train (min) & Break-even evals", rows)


def superres(o, R):
    s = jload(os.path.join(R, "superres", "superres.json"))
    if not s:
        o.missing.append("superres"); return
    o.summary["superres"] = s
    o.macro("SRop", f(s["op_fine"]["mean"])); o.macro("SRopUp", f(s["op_coarse_up"]["mean"]))
    o.macro("SRsolverUp", f(s["solver_coarse_up"]["mean"])); o.macro("SRn", str(s["n"]))


def field(o, R):
    V = [("none", "None"), ("white", "White noise"), ("gp", "GP (time-correlated)"), ("creep", "Secondary compression"),
         ("creep_gp", "Secondary compr.\\ + GP")]
    rows, per = [], {}
    for v, nm in V:
        S = jload(os.path.join(R, f"field_{v}", "field_summary.json"))
        Rr = jload(os.path.join(R, f"field_{v}", "field_results.json"))
        if not S:
            o.missing.append(f"field_{v}"); continue
        o.summary[f"field_{v}"] = S
        for T in sorted(S, key=float):
            x = S[T]
            asa = "--" if x["asaoka_final_abs_err_mm_mean"] is None else f"{x['asaoka_final_abs_err_mm_mean']:.0f} ({x['asaoka_n_valid']})"
            ours = "--" if x["ours_final_abs_err_mm_same_plates"] is None else f"{x['ours_final_abs_err_mm_same_plates']:.0f}"
            ex = "--" if x["extra_param_median"] is None else f"{x['extra_param_median']:.0f}"
            rows.append(f"{nm if T == sorted(S, key=float)[0] else ''} & {float(T):.0f} & {pct(x['cover50_forecast_mean'],0)} & "
                        f"{pct(x['cover90_forecast_mean'],0)} & {x['width90_forecast_mm_mean']:.0f} & {x['mae_forecast_mm_mean']:.1f} & "
                        f"{x['bias_forecast_mm_mean']:+.1f} & {x['final_in_90']}/{x['n_plates']} & {ours} & {asa} & {ex} \\\\")
            k = {"none": "N", "white": "W", "gp": "G", "creep": "C", "creep_gp": "CG"}[v] + {5: "a", 10: "b", 20: "c"}[int(float(T))]
            o.macro(f"FCov{k}", pct(x["cover90_forecast_mean"], 0)); o.macro(f"FMae{k}", f"{x['mae_forecast_mm_mean']:.1f}")
            o.macro(f"FBias{k}", f"{x['bias_forecast_mm_mean']:+.1f}"); o.macro(f"FWid{k}", f"{x['width90_forecast_mm_mean']:.0f}")
            o.macro(f"FFin{k}", f"{x['final_in_90']}/{x['n_plates']}")
            if x["asaoka_final_abs_err_mm_mean"] is not None:
                o.macro(f"FAsa{k}", f"{x['asaoka_final_abs_err_mm_mean']:.0f}"); o.macro(f"FOurs{k}", f"{x['ours_final_abs_err_mm_same_plates']:.0f}")
                o.macro(f"FAsaN{k}", str(x["asaoka_n_valid"]))
            if x["extra_param_median"] is not None:
                o.macro(f"FPar{k}", f"{x['extra_param_median']:.0f}")
            o.macro("FkvMed", f"{x['kv_post_median_m_per_yr']:.3f}") if v == "none" and float(T) == 20 else None
        if Rr:
            nc = sum(not ((r.get("mcmc") or {}).get("rhat_max", 9) <= 1.05 and (r.get("mcmc") or {}).get("ess_min", 0) >= 200) for r in Rr["rows"])
            o.macro("FUnconv" + {"none": "N", "white": "W", "gp": "G", "creep": "C", "creep_gp": "CG"}[v], str(nc))
            o.summary[f"field_{v}_unconverged_rows"] = nc
        rows.append("\\midrule")
        if Rr:
            for r in Rr["rows"]:
                per.setdefault((r["plate"], r["T"]), {})[v] = r
    if rows:
        rows = rows[:-1]
        table(o, "tab:field", "Chittagong container yard: blind forecasts from the first $T$ days of monitoring after the fill, "
              "13 settlement plates, by discrepancy model. Coverage = fraction of held-out readings inside the posterior-predictive "
              "50\\% / 90\\% band (mean over plates); width = mean 90\\% band width; MAE and bias of the predictive median over "
              "held-out readings (bias $<0$: under-prediction). Final = plates whose last reading lies in the 90\\% band. "
              "Last two error columns: mean absolute error of the final settlement for our median and for Asaoka's method "
              "on the plates where Asaoka gives a finite estimate (count in brackets). Extra = posterior median of "
              "$\\sigma_d$ (mm; white noise, GP, secondary compression + GP) or $C_{\\alpha\\varepsilon}H$ (mm per log cycle; "
              "secondary compression). Rows (plate, $T$) that did not pass the convergence check after the longest reruns: "
              + "; ".join(f"{nm} {o.summary.get(f'field_{v}_unconverged_rows', '--')}" for v, nm in V)
              + " (of 39 each; Section~\\ref{sec:field}).",
              "llrrrrrcrrr", "Discrepancy & $T$ (d) & Cov.\\ 50\\% & Cov.\\ 90\\% & Width & MAE & Bias & Final & Ours & Asaoka & Extra", rows)
        o.macro("FPlates", "13")
    if per:
        lines = ["% AUTO-GENERATED by fill_results.py: per-plate field results (supplementary).",
                 "\\begin{table}[p]\\centering\\caption{Per-plate blind-forecast results (90\\% coverage of held-out readings / MAE in mm).}",
                 "\\label{tab:fieldplates}\\scriptsize\\begin{tabular}{llccccc}\\toprule",
                 "Plate & $T$ (d) & None & White & GP & Sec.\\ comp. & Sec.\\ comp.\\ + GP\\\\ \\midrule"]
        for (pl, T) in sorted(per, key=lambda k: (int(k[0][2:]), k[1])):
            d = per[(pl, T)]
            cell = lambda v: "--" if v not in d or d[v]["cover90_forecast"] is None else f"{100*d[v]['cover90_forecast']:.0f}\\% / {d[v]['mae_forecast_mm']:.0f}"
            lines.append(f"{pl} & {T:.0f} & {cell('none')} & {cell('white')} & {cell('gp')} & {cell('creep')} & {cell('creep_gp')} \\\\")
        lines += ["\\bottomrule\\end{tabular}\\end{table}"]
        open(os.path.join(HERE, "field_per_plate.tex"), "w").write("\n".join(lines) + "\n")


def lam_study(o, R):
    ood = jload(os.path.join(R, "ood", "ood_metrics.json")) or {}

    def get(run):
        m = ood.get(run, {}).get("in_distribution")
        if m is None:
            st = jload(os.path.join(R, run, "results.json"))
            m = st and st.get("staged_test", {}).get("spacetime")
        if m is None:
            st = jload(os.path.join(R, run, "staged.json"))
            m = st
        return m
    fam = {"PI-FNO (load as channels)": {"100": {0: "fno_100", 0.1: "pifno_100", 1: "pifno_100_l1", 3: "pifno_100_l3", 10: "pifno_100_l10"},
                                         "2000": {0: "fno_full", 0.1: "pifno_full", 1: "pifno_full_l1"}},
           "Duhamel operator (2-D)": {"100": {0: "st2d_100_nophys", 0.1: "st2d_100", 1: "st2d_100_l1", 3: "st2d_100_l3", 10: "st2d_100_l10"},
                                      "2000": {0.1: "st2d_full", 1: "st2d_full_l1"}}}
    lams = [0, 0.1, 1, 3, 10]; rows = []
    for nm, groups in fam.items():
        for lab, runs in groups.items():
            cells = []
            for L in lams:
                m = get(runs[L]) if L in runs else None
                cells.append("--" if m is None else f"{m['rel_l2_mean']:.3f}")
                if m is not None:
                    key = ("P" if nm.startswith("PI") else "D") + ("h" if lab == "100" else "f") + {0: "z", 0.1: "a", 1: "b", 3: "c", 10: "d"}[L]
                    o.macro(f"Lam{key}", f"{m['rel_l2_mean']:.3f}"); o.macro(f"LamS{key}", f"{m['settle_all_mae_mm']:.1f}")
            rows.append(f"{nm} & {lab} & " + " & ".join(cells) + " \\\\")
    table(o, "tab:lambda", "Effect of the physics-loss weight $\\lambda$: mean relative $L_2$ error of $u$ on the 200 staged-load test "
          "cases. Labels = training cases with solver labels; all 2000 cases enter the physics loss. $\\lambda = 0$ is purely data-driven.",
          "llccccc", "Model & Labels & $\\lambda=0$ & 0.1 & 1 & 3 & 10", rows)


def tuning(o, R):
    ood = jload(os.path.join(R, "ood", "ood_metrics.json")) or {}
    NM = {"pifno": "PI-FNO, load as channels", "unet": "U-Net", "deeponet": "DeepONet",
          "duhamel_fno": "Duhamel operator, FNO (2-D)", "duhamel_deeponet": "Duhamel operator, DeepONet"}
    rows = []
    for fam in ["deeponet", "unet", "pifno", "duhamel_deeponet", "duhamel_fno"]:
        s = jload(os.path.join(R, "hpo", fam, "summary.json"))
        if not s or "test_rel_l2_final" not in s:
            o.missing.append(f"hpo/{fam}"); continue
        m = ood.get(f"tuned/{fam}", {}).get("in_distribution")
        if m is None:                                            # same staged evaluator as the default models
            st = jload(os.path.join(R, "tuned", fam, "staged.json"))
            rj = jload(os.path.join(R, "tuned", fam, "results.json"))
            m = st or (rj and (rj.get("staged_test", {}).get("spacetime") or next((v for v in rj.get("staged_test", {}).values() if isinstance(v, dict)), None)))
        cfg = ", ".join(f"{k}={v}" for k, v in s["best"]["config"].items())
        default_val = s["trials"][0]["val_rel_l2"]
        rows.append(f"{NM[fam]} & {s['n_trials']}$\\times${s['search_epochs']} & {s['search_seconds']/60:.0f} & "
                    f"{default_val:.3f} & {s['best']['val_rel_l2']:.3f} & \\scriptsize{{{cfg}}} & "
                    + (f"{m['rel_l2_mean']:.4f} & {m['settle_all_mae_mm']:.1f} & {pct(m['rebound_frac'])}" if m else
                       f"{s['test_rel_l2_final']:.4f} & -- & --") + " \\\\")
        k = {"pifno": "PF", "unet": "UN", "deeponet": "DO", "duhamel_fno": "DF", "duhamel_deeponet": "DD"}[fam]
        o.macro(f"Tun{k}", f"{(m or {}).get('rel_l2_mean', s['test_rel_l2_final']):.4f}")
        if m:
            o.macro(f"TunS{k}", f"{m['settle_all_mae_mm']:.1f}"); o.macro(f"TunR{k}", pct(m["rebound_frac"]))
        o.summary[f"hpo_{fam}"] = s
    if rows:
        table(o, "tab:tuning", "Equal-budget hyperparameter search. Every family gets 8 configurations $\\times$ 30 epochs on 1800 "
              "training cases (trial 1 = default), selected on 200 validation cases; the selected configuration is retrained for "
              "100 epochs on all 2000 cases and scored once on the 200 test cases. Search time = total training wall-clock time.",
              "lcrrrlrrr", "Model & Budget & Search (min) & Val.\\ default & Val.\\ best & Selected & Test rel.\\ $L_2$ & Settl.\\ MAE & Rebound", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "..", "code", "runs"))
    a = ap.parse_args(); R = a.runs; o = Out()
    forward_tables(o, R); sweep(o, R); inverse_tables(o, R); nonlinear(o, R); cost(o, R); superres(o, R); field(o, R); lam_study(o, R); tuning(o, R)
    head = [f"% AUTO-GENERATED by fill_results.py on {datetime.date.today()} from {os.path.abspath(R)}. Do not edit by hand."]
    if o.missing:
        head.append("% MISSING RUNS (left out): " + ", ".join(o.missing))
    head.append("\\providecommand{\\resultsource}{}")
    # macros go to the preamble (results_macros.tex); table floats are input inside the Results section (results_tables.tex)
    open(os.path.join(HERE, "results_macros.tex"), "w").write("\n".join(head + o.macros) + "\n")
    open(os.path.join(HERE, "results_tables.tex"), "w").write("\n".join(head[:1] + o.lines) + "\n")
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)      # one file per table, input where first discussed
    for lab, L in o.tables.items():
        open(os.path.join(HERE, "tables", lab.replace("tab:", "tab_") + ".tex"), "w").write("\n".join(head[:1] + L) + "\n")
    json.dump(o.summary, open(os.path.join(HERE, "results_summary.json"), "w"), indent=1, default=str)
    print("wrote results_macros.tex + results_tables.tex; missing:", o.missing or "none")


if __name__ == "__main__":
    main()
