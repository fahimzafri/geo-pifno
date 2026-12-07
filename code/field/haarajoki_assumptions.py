"""Derived numbers for the Haarajoki modelling-assumptions table (field_data/haarajoki/ASSUMPTIONS.md).

Every input below is copied from a cited source; this script only does the arithmetic so that each derived value in the
table can be traced. Output: field_data/haarajoki/processed/assumption_numbers.json

    python field/haarajoki_assumptions.py
"""
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "field_data", "haarajoki")
OUT = os.path.join(ROOT, "processed", "assumption_numbers.json")

# ---- sources ------------------------------------------------------------------------------------------------------
# Lojander & Vepsalainen (2001), Finnra Reports 54/2001 (LV2001): p8 (Fig 1 and text), p10 (layer table under Fig 3)
H_FILL, GAMMA_FILL, CREST_W = 2.9, 20.7, 8.0           # m, kN/m3, m (LV2001 p8)
SLOPE = 2.0                                            # 1V:2H (Yildiz et al. 2009, "slopes have a gradient of 1:2")
PLATFORM_H = 0.4                                       # m crushed layer before instrumentation (LV2001 p8)
LAYER_BOTTOM = [1, 2, 5, 7, 8, 9, 10, 12, 15, 18, 22.2]                  # m (LV2001 p10)
SIGMA_Z = [61.0, 59.8, 53.7, 47.6, 45.1, 43.9, 40.3, 36.6, 31.7, 28.1, 23.2]  # kPa, centreline (LV2001 p10)
SIGMA_V0 = [7, 14, 29, 35, 39, 42, 46, 53, 64, 92, 121]                  # kPa "vallitseva" sigma'v0 (LV2001 p10)
SIGMA_C = [80, 60, 52, 52, 60, 70, 82, 95, 99, 129, 121]                  # kPa (LV2001 p10)
# Drains: Yildiz, Karstunen & Krenn (2009) Int J Geomech 9(4), Table 5 and text
S_DRAIN, W_DRAIN, T_DRAIN, L_DRAIN, D_MANDREL = 1.0, 0.0987, 0.00683, 15.0, 0.100
DS_OVER_DM, KH_OVER_KS = 5.0, 20.0                     # back-calculated by Yildiz et al. (2009)
# Permeability: Heikkila (Arcus Oy) FEM parameters, LV2001 p38 "Taulukko 3" (kx, ky in m/s); clay layers Savi 1-5
KX = [1.06e-9, 3.37e-10, 3.84e-10, 3.84e-10, 7.93e-10]
KY = [5.29e-10, 2.88e-10, 2.22e-10, 2.22e-10, 3.96e-10]
K_CRUST = (1.15e-9, 1.16e-9)
# Liite 2 (LV2001 p57): falling-head permeability oedometer, 4.34 m: k1 at zero strain and beta_k (two fits)
LIITE2 = dict(taylor=(0.7839e-9, 8.65), casagrande=(1.6482e-9, 8.47))
E0_4M = 2.9                                            # Yildiz et al. (2009) Table 2, layer 3c (4-5 m)
# Secondary compression: LV2001 section 4.6: C_alpha,eps "suurimmillaan 1...2 %"
C_AE = (0.01, 0.02)
CLAY_BOTTOM = 22.2
T_RECORD_DAYS = 1320                                   # 1.8.97 -> 13.3.01 (Fig 5b time axis)
DEPTH_PIEZO = 7.2                                      # m (Fig 6b), excess at 7.2 m after day 300 from Fig 6b markers
# Yildiz et al. (2009) Tables 2-3: layer depths, e0, POP (kPa), gamma (kN/m3), kappa, lambda (MCC, ln p')
Y_LAYERS = [(0.0, 1.0, 1.4, 76.5, 17.0, 0.006, 0.12), (1.0, 2.0, 1.4, 60.0, 17.0, 0.009, 0.21),
            (2.0, 3.0, 2.9, 38.0, 14.0, 0.033, 1.33), (3.0, 4.0, 2.9, 34.0, 14.0, 0.033, 1.33),
            (4.0, 5.0, 2.9, 30.0, 14.0, 0.033, 1.33), (5.0, 7.0, 2.8, 24.0, 14.0, 0.037, 0.96),
            (7.0, 10.0, 2.3, 21.0, 15.0, 0.026, 0.65), (10.0, 12.0, 2.2, 28.5, 15.0, 0.031, 1.16),
            (12.0, 15.0, 2.2, 33.5, 15.0, 0.033, 1.06), (15.0, 18.0, 2.0, 17.0, 16.0, 0.026, 0.45),
            (18.0, 22.0, 1.4, 1.0, 17.0, 0.009, 0.10)]
GAMMA_W = 9.81
CV_REPORT = dict(NC_m2_per_yr=0.1, OC_m2_per_yr=(2.0, 10.0))   # LV2001 p10
PROC = os.path.join(ROOT, "processed")


def osterberg_centre(z, q, b, a):
    """Vertical stress increase under the centreline of a symmetric embankment (crest half-width b, slope width a)
    on an elastic half-space (Osterberg 1957): twice the half-embankment value."""
    a1 = np.arctan((a + b) / z) - np.arctan(b / z)
    a2 = np.arctan(b / z)
    return 2 * q / np.pi * (((a + b) / a) * (a1 + a2) - (b / a) * a2)


def main():
    out = {}
    q = H_FILL * GAMMA_FILL
    out["q_fill_total_kPa"] = q
    out["q_platform_kPa"] = PLATFORM_H * GAMMA_FILL
    out["q_after_platform_kPa"] = (H_FILL - PLATFORM_H) * GAMMA_FILL
    out["base_width_m"] = CREST_W + 2 * SLOPE * H_FILL
    # elastic stress check vs the report's sigma_z column (layer bottoms)
    z = np.array(LAYER_BOTTOM, float); sz = np.array(SIGMA_Z)
    ost = osterberg_centre(z, q, CREST_W / 2, SLOPE * H_FILL)
    out["osterberg_at_layer_bottoms_kPa"] = [round(float(v), 1) for v in ost]
    out["report_sigma_z_kPa"] = SIGMA_Z
    out["report_minus_osterberg_kPa"] = [round(float(v), 1) for v in sz - ost]
    # implied fill unit weight if the report used the same 2-D formula: least squares scale
    scale = float(np.sum(sz * ost) / np.sum(ost ** 2))
    out["report_over_osterberg_ls_scale"] = scale
    out["implied_gamma_fill_kN_m3"] = scale * GAMMA_FILL
    out["sigma_z_at_7.2m_report_interp_kPa"] = float(np.interp(DEPTH_PIEZO, z, sz))
    out["sigma_z_at_7.2m_osterberg_kPa"] = float(osterberg_centre(np.array([DEPTH_PIEZO]), q, CREST_W / 2, SLOPE * H_FILL)[0])
    # load exceeds preconsolidation?
    out["layers_where_sigma_v0_plus_sigma_z_exceeds_sigma_c"] = int(np.sum(np.array(SIGMA_V0) + sz > np.array(SIGMA_C)))
    # drains
    dw = 2 * (W_DRAIN + T_DRAIN) / np.pi
    out["dw_hansbo_mm"] = dw * 1e3
    out["De_square_m"] = 1.128 * S_DRAIN                  # De = 1.13 S (square); plane-strain 2B = De (B = R)
    out["drain_penetration_frac"] = L_DRAIN / CLAY_BOTTOM
    out["smear_ds_m_yildiz"] = DS_OVER_DM * D_MANDREL
    out["ks_over_kh_yildiz"] = 1 / KH_OVER_KS
    # model grid (as the Chittagong case: 4 unit cells wide, 64 x 32)
    width = 4 * out["De_square_m"]
    out["model_width_m"] = width
    out["dx_m"] = width / 64
    out["dz_m"] = CLAY_BOTTOM / 32
    out["dt_days_nt48"] = T_RECORD_DAYS / 48
    out["dt_days_nt96"] = T_RECORD_DAYS / 96
    # permeability summaries (clay layers of Heikkila's Table 3)
    kx, ky = np.array(KX), np.array(KY)
    out["heikkila_ky_geomean_m_s"] = float(np.exp(np.mean(np.log(ky))))
    out["heikkila_kx_geomean_m_s"] = float(np.exp(np.mean(np.log(kx))))
    out["heikkila_kx_over_ky"] = [round(float(v), 2) for v in kx / ky]
    out["heikkila_kx_over_ky_geomean"] = float(np.exp(np.mean(np.log(kx / ky))))
    out["heikkila_ky_geomean_m_day"] = out["heikkila_ky_geomean_m_s"] * 86400
    # Liite 2: k = k1 * 10^(-beta_k * eps)  ->  per unit void-ratio change: C_k = (1 + e0) / beta_k
    out["liite2_Ck_from_beta_k"] = {n: (1 + E0_4M) / b for n, (k1, b) in LIITE2.items()}
    out["yildiz_Ck_0.5e0_at_4m"] = 0.5 * E0_4M
    # creep prior: S_alpha = C_alpha,eps * H (mm per log cycle)
    out["S_alpha_mm_per_log_cycle_range"] = [c * CLAY_BOTTOM * 1e3 for c in C_AE]
    out["S_alpha_median_geomean_mm"] = float(np.sqrt(np.prod([c * CLAY_BOTTOM * 1e3 for c in C_AE])))
    # ---- pore-pressure response at the piezometers: (peak - initial) / sigma_z (2-D elastic, gamma = 20.7)
    import csv
    resp = {}
    for fname, tag in (("pvd_pwp_fig6b.csv", "pvd_35883"), ("nodrain_pwp_fig6a.csv", "nodrain_35837")):
        rows = [r for r in csv.reader(open(os.path.join(PROC, fname))) if r and not r[0].startswith("#") and r[0] != "depth_m"]
        for zs in sorted(set(r[0] for r in rows), key=float):
            d = [(float(r[1]), float(r[3])) for r in rows if r[0] == zs and float(r[1]) < 1000]   # original gauges only
            if not d:
                continue
            d.sort(); u0 = d[0][1]; upk = max(u for _, u in d); late = [u for t, u in d if t > 300]
            szz = float(osterberg_centre(np.array([float(zs)]), q, CREST_W / 2, SLOPE * H_FILL)[0])
            resp[f"{tag}_{zs}m"] = dict(u_first=u0, day_first=d[0][0], u_peak=upk, day_peak=[t for t, u in d if u == upk][0],
                                        sigma_z=round(szz, 1), peak_rise=round(upk - u0, 1), peak_rise_over_sigma_z=round((upk - u0) / szz, 3),
                                        late_mean_minus_first=round(float(np.mean(late)) - u0, 1) if late else None)
    out["piezometer_response"] = resp
    # ---- 1-D primary settlement and secant m_v under the centreline (Yildiz Tables 2-3, MCC kappa/lambda in ln p')
    sv, rows = 0.0, []
    for z0, z1, e0, pop, g, ka, la in Y_LAYERS:
        h = z1 - z0; zm = 0.5 * (z0 + z1)
        s0 = sv + 0.5 * h * (g - GAMMA_W); sv += h * (g - GAMMA_W)                 # GWT at the surface
        sp = s0 + pop; dsz = float(osterberg_centre(np.array([zm]), q, CREST_W / 2, SLOPE * H_FILL)[0]); s1 = s0 + dsz
        de = ka * np.log(min(s1, sp) / s0) + (la * np.log(s1 / sp) if s1 > sp else 0.0)
        eps = de / (1 + e0)
        rows.append(dict(layer=f"{z0}-{z1}", sigma_v0=round(s0, 1), sigma_p=round(sp, 1), dsigma=round(dsz, 1),
                         eps=round(float(eps), 4), settlement_mm=round(float(eps * h * 1e3), 1), mv_secant=float(eps / dsz)))
    out["yildiz_1d_layers"] = rows
    out["yildiz_1d_primary_settlement_mm"] = round(sum(r["settlement_mm"] for r in rows), 1)
    w = np.array([float(r["layer"].split("-")[1]) - float(r["layer"].split("-")[0]) for r in rows])
    mvs = np.array([r["mv_secant"] for r in rows])
    out["mv_thickness_avg_0_22m_per_kPa"] = float(np.sum(w * mvs) / np.sum(w))
    clay = np.array([float(r["layer"].split("-")[0]) >= 2.0 for r in rows])
    out["mv_thickness_avg_2_22m_per_kPa"] = float(np.sum(w[clay] * mvs[clay]) / np.sum(w[clay]))
    kv = out["heikkila_ky_geomean_m_s"] * 86400 * 365.25                          # m/yr
    out["cv_implied_by_ky_geomean_and_mv_2_22m_m2_per_yr"] = kv / (out["mv_thickness_avg_2_22m_per_kPa"] * GAMMA_W)
    out["cv_report"] = CV_REPORT
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
