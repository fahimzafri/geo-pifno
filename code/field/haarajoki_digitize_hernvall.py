"""Digitize Fig 5.1 of Hernvall (2021): measured centreline settlement of the Haarajoki no-drain section to ~3900 days.

Source: Hernvall, H. (2021). Changes in undrained shear strength as a function of time under embankments. Final report,
BIG project A2017:14, Chalmers University of Technology. PDF page 27, Fig 5.1 (a: linear time axis, b: log time axis).
The figure is an embedded vector form; markers are read exactly from the drawing commands (pdftocairo -svg) and the
axes are calibrated from the drawn tick marks, matched to the tick labels found by pdftotext -bbox.

The figure's time origin is not stated. Its markers coincide with the LV2001 Fig 4a reading dates (half-yearly from
23.2.98) when its day 0 is taken as 1.8.1997, the LV2001 origin, so no shift is applied (TAU = 0). As a check, the
rms difference to the LV2001 no-drain record (Fig 4a readings and Fig 5a trace, day >= 50) is scanned over shifts.

python field/haarajoki_digitize_hernvall.py
"""
import json, os, re, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgpaths import paths

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "field_data", "haarajoki")
OUT = os.path.join(ROOT, "processed")
PDF = os.path.join(ROOT, "literature", "hernvall_dl", "Hernvall2021_BIG_A2017-14.pdf")
PAGE = 27
SVG = os.path.join(ROOT, "raw", "svg", "hernvall_p27.svg")
TICK_SW = (0.6, 0.7)           # stroke width of the axis tick marks (pt)
TAU = 0.0                      # day (LV2001, from 1.8.1997) = t_fig + TAU; see the module docstring
MARKER_W = 4.7                 # width of the triangle markers (pt); bbox centre = data point (matplotlib '^')


def words():
    xml = subprocess.run(["pdftotext", "-f", str(PAGE), "-l", str(PAGE), "-bbox", PDF, "-"], capture_output=True, text=True).stdout
    return [dict(x=0.5 * (float(a) + float(c)), y=0.5 * (float(b) + float(d)), t=t) for a, b, c, d, t in
            re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', xml)]


def fit(pairs):
    """pairs of (value, coordinate) -> (to_value, rms residual in value units)."""
    v, c = np.array(pairs, float).T
    k, b = np.polyfit(v, c, 1)
    return (lambda cc: (np.asarray(cc) - b) / k), float(np.sqrt(np.mean(((c - b) / k - v) ** 2)))


def axis_pairs(W, ticks, along, box, parse):
    """Match each tick label in box to the nearest tick (within 6 pt along the axis)."""
    out = []
    for w in W:
        if box[0] <= w["x"] <= box[2] and box[1] <= w["y"] <= box[3]:
            try:
                val = parse(w["t"])
            except ValueError:
                continue
            c = w[along]; t = ticks[np.argmin(abs(ticks - c))]
            if abs(t - c) < 6:
                out.append((val, t))
    return out


def main():
    if not os.path.exists(SVG):
        os.makedirs(os.path.dirname(SVG), exist_ok=True)
        subprocess.run(["pdftocairo", "-svg", "-f", str(PAGE), "-l", str(PAGE), PDF, SVG], check=True)
    P = paths(SVG, follow_sources=True)
    W = words()
    rep = {}

    frames = [np.array(r["pts"]) for r in P if len(r["pts"]) == 4 and np.ptp(np.array(r["pts"])[:, 0]) > 190
              and np.ptp(np.array(r["pts"])[:, 0]) < 200 and r["fill"] and r["fill"] != "none"]
    frames = sorted({(round(f[:, 0].min(), 2), round(f[:, 1].min(), 2), round(f[:, 0].max(), 2), round(f[:, 1].max(), 2)) for f in frames})
    assert len(frames) == 2, frames
    fa, fb = frames
    tk = [np.array(r["pts"]) for r in P if len(r["pts"]) == 2 and TICK_SW[0] < r["sw"] < TICK_SW[1]]
    ytk = lambda f: np.array(sorted({round(t[0, 1], 2) for t in tk if abs(t[0, 1] - t[1, 1]) < 0.05 and abs(min(t[:, 0]) - f[0]) < 3.5}))
    xtk = lambda f: np.array(sorted({round(t[0, 0], 2) for t in tk if abs(t[0, 0] - t[1, 0]) < 0.05 and abs(min(t[:, 1]) - f[1]) < 3.5 and f[0] - 1 <= t[0, 0] <= f[2] + 1}))

    # panel a: linear axes
    ya, rya = fit(axis_pairs(W, ytk(fa), "y", (fa[0] - 20, fa[1] - 8, fa[0] - 1, fa[3] + 8), float))
    xa, rxa = fit(axis_pairs(W, xtk(fa), "x", (fa[0] - 8, fa[1] - 18, fa[2] + 12, fa[1] - 1), float))
    # panel b: y linear; x log10 from the decade ticks 10, 100, 1000 (the axis is symmetric-log below 10 days)
    yb, ryb = fit(axis_pairs(W, ytk(fb), "y", (fb[0] - 20, fb[1] - 8, fb[0] - 1, fb[3] + 8), float))
    xt_b = xtk(fb)
    dec = []
    for w in W:                                  # labels '10' followed by a superscript exponent
        if fb[0] <= w["x"] <= fb[2] and fb[1] - 18 <= w["y"] <= fb[1] - 1 and w["t"] == "10":
            e = [u for u in W if 0 < u["x"] - w["x"] < 9 and abs(u["y"] - w["y"]) < 3 and u["t"].isdigit()]
            if e:
                t = xt_b[np.argmin(abs(xt_b - w["x"]))]
                dec.append((int(e[0]["t"]), t))
    dec = [d for d in dec if d[0] >= 1]
    lxb, rxb = fit(dec)
    rep.update(frame_a=fa, frame_b=fb, calib_rms_a_mm=rya, calib_rms_a_days=rxa, calib_rms_b_mm=ryb, calib_rms_b_log10=rxb,
               n_decades_b=len(dec), pt_per_100mm=None)

    # markers (filled and outline drawn separately; merge coincident centres); drop the legend entry of each panel
    M = []
    for r in P:
        q = np.array(r["pts"])
        if len(q) == 3 and abs(np.ptp(q[:, 0]) - MARKER_W) < 0.1:
            c = (0.5 * (q[:, 0].min() + q[:, 0].max()), 0.5 * (q[:, 1].min() + q[:, 1].max()))
            if not any(abs(c[0] - m[0]) < 0.3 and abs(c[1] - m[1]) < 0.3 for m in M):
                M.append(c)
    M = np.array(M)
    leg = [w for w in W if w["t"] == "Settlements"]
    def data_markers(f):
        m = M[(M[:, 0] > f[0] - 3) & (M[:, 0] < f[2] + 3) & (M[:, 1] > f[1] - 3) & (M[:, 1] < f[3] + 3)]
        for w in leg:                            # legend symbol sits just left of its 'Settlements' label
            m = m[~((abs(m[:, 1] - w["y"]) < 3) & (m[:, 0] < w["x"]) & (w["x"] - m[:, 0] < 40))]
        return m[np.argsort(m[:, 0])]
    ma, mb = data_markers(fa), data_markers(fb)
    ta, sa = xa(ma[:, 0]), ya(ma[:, 1])
    tb, sb = 10 ** lxb(mb[:, 0]), yb(mb[:, 1])
    assert len(ma) == len(mb), (len(ma), len(mb))
    rep["n_markers"] = len(ma)
    rep["panel_b_minus_a_settlement_mm_maxabs"] = float(np.max(abs(sb - sa)))
    ok = tb >= 10                                # log axis valid from 10 days
    rep["panel_b_minus_a_time_days"] = {f"{a:.0f}": round(float(b - a), 1) for a, b in zip(ta[ok], tb[ok])}
    rep["panel_b_over_a_time_ratio_late"] = [round(float(b / a), 4) for a, b in zip(ta[ok][-5:], tb[ok][-5:])]

    # time origin: shift tau (days) so that day_LV2001 = t_fig + tau, matched to the LV2001 no-drain record
    def csv(name):
        L = [l.strip().split(",") for l in open(os.path.join(OUT, name)) if not l.startswith("#")]
        return {h: np.array([float(r[i]) if h != "date" else 0.0 for r in L[1:]]) for i, h in enumerate(L[0])}
    f4a, f5a = csv("nodrain_settlement_cl_fig4a.csv"), csv("nodrain_settlement_cl_fig5a.csv")
    ref_t = np.concatenate([f4a["day"][f4a["day"] >= 50], f5a["day"][f5a["day"] >= 50]])
    ref_s = np.concatenate([f4a["settlement_mm"][f4a["day"] >= 50], f5a["settlement_mm"][f5a["day"] >= 50]])
    o = np.argsort(ref_t); ref_t, ref_s = ref_t[o], ref_s[o]
    taus = np.arange(-40, 40.01, 0.5); rms = []
    for tau in taus:
        d = ta + tau; k = (d >= 50) & (d <= ref_t.max())
        rms.append(np.sqrt(np.mean((sa[k] - np.interp(d[k], ref_t, ref_s)) ** 2)))
    rms = np.array(rms); tau = TAU
    rep["time_shift_scan"] = {"tau_used_days": tau, "tau_best_days": float(taus[np.argmin(rms)]), "rms_best_mm": float(rms.min()), "rms_tau0_mm": float(rms[taus == 0][0]),
                              "rms_tau21_mm": float(rms[taus == 21][0]) if 21 in taus else None,
                              "tau_with_rms_within_1mm_of_best": [float(taus[rms <= rms.min() + 1].min()), float(taus[rms <= rms.min() + 1].max())]}
    d = ta + tau
    pair = {}
    for t, v in zip(f4a["day"], f4a["settlement_mm"]):      # same reading in both sources: nearest marker within 7 days
        j = np.argmin(abs(d - t))
        if abs(d[j] - t) <= 7 and t >= 50:
            pair[f"{t:.0f}"] = dict(dt_days=round(float(d[j] - t), 1), ds_mm=round(float(sa[j] - v), 1))
    rep["same_reading_vs_lv2001_fig4a"] = pair
    rep["check_minus_lv2001_fig4a_mm"] = {f"{t:.0f}": round(float(np.interp(t, d, sa) - s), 1) for t, s in zip(f4a["day"], f4a["settlement_mm"]) if d[0] <= t <= d[-1] and t >= 50}

    with open(os.path.join(OUT, "nodrain_settlement_cl_hernvall_fig51.csv"), "w") as f:
        f.write("# Hernvall (2021) Fig 5.1a 'Settlements' (measured), no-drain section, centreline; vector markers (PDF p27)\n"
                f"# t_fig = time on the figure axis (panel a; panel b = log axis, same markers); day = t_fig + {tau:g}, day 0 = 1997-08-01 (markers fall on the LV2001 Fig 4a reading dates)\n"
                "t_fig_days,t_fig_days_panel_b,day,settlement_mm\n")
        for a, b, s in zip(ta, tb, sa):
            f.write(f"{a:.1f},{b:.1f},{a + tau:.1f},{s:.1f}\n")
    rp = os.path.join(OUT, "digitize_report.json")
    R = json.load(open(rp)) if os.path.exists(rp) else {}
    R["hernvall2021_fig51"] = rep
    json.dump(R, open(rp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(rep, indent=1, default=str))
    for a, b, s in zip(ta, tb, sa):
        print(f"{a:8.1f} {b:8.1f} {a + tau:8.1f} {s:7.1f}")


if __name__ == "__main__":
    main()
