"""Digitize the Haarajoki test embankment records from Finnra Reports 54/2001 (Lojander & Vepsalainen 2001).

Vector charts (Figs 4a, 4b, 6a, 6b, 12a, 12b, 14) are read exactly from the PDF drawing commands (pdftocairo -svg);
axes are calibrated by least squares from the tick labels (pdftotext -bbox), snapped to the drawn tick marks.
Raster charts (Figs 5a, 5b; 72 dpi images) are traced pixel by pixel. Every series is cross-checked against an
independent figure where one exists, and the calibration residuals and cross-check differences are written to
processed/digitize_report.json.

python field/haarajoki_digitize.py      (needs poppler: pdftocairo, pdftotext, pdfimages)
"""
import datetime as dt
import json, os, re, subprocess, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svgpaths import paths

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "field_data", "haarajoki")
RAW, OUT = os.path.join(ROOT, "raw"), os.path.join(ROOT, "processed")
PDF = os.path.join(RAW, "3200700haarajoenkoepenkpain.pdf")
T0 = dt.date(1997, 8, 1)                                  # day 0 = first tick of the date axes of Figs 4, 5 (the first
                                                          # measurement was on 31.7.1997, LV2001 p11)
T12 = (dt.date(1997, 8, 22) - T0).days                    # month 0 of Figs 12a/b and 14 = 22.8.97 (end of construction):
                                                          # Fig 12 at 0/6/12/18/24 months = Fig 4b on 22.8.97/23.2.98/...
MO = 365.25 / 12
REPORT = {}


# ----------------------------------------------------------------------------------------------- helpers
def page_svg(p):
    f = os.path.join(RAW, "svg", f"p{p}.svg")
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        subprocess.run(["pdftocairo", "-svg", "-f", str(p), "-l", str(p), PDF, f], check=True)
    return paths(f)


def words(p):
    xml = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-bbox", PDF, "-"], capture_output=True, text=True).stdout
    return [dict(x0=float(a), y0=float(b), x1=float(c), y1=float(d), t=t) for a, b, c, d, t in
            re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>', xml)]


def ddate(s):
    d, m, y = (int(v) for v in s.split("."))
    return dt.date(1900 + y if y > 50 else 2000 + y, m, d)


def days(d):
    return (d - T0).days


def ticks(P, orient, box):
    """Short thin tick marks inside box; orient 'h' (horizontal ticks on a y-axis) or 'v'."""
    out = []
    x0, y0, x1, y1 = box
    for r in P:
        q = r["pts"]
        if len(q) != 2 or not r["stroke"]:
            continue
        (a, b), (c, d) = q
        if orient == "h" and abs(b - d) < 0.05 and 0.5 < abs(a - c) < 6 and x0 <= min(a, c) <= x1 and y0 <= b <= y1:
            out.append(b)
        if orient == "v" and abs(a - c) < 0.05 and 0.5 < abs(b - d) < 6 and y0 <= min(b, d) <= y1 and x0 <= a <= x1:
            out.append(a)
    return np.array(sorted(set(round(v, 2) for v in out)))


def gridlines(P, frame, axis):
    """Coordinates of full-length thin grid lines inside frame (x0, y0, x1, y1): horizontal lines for axis 'y'."""
    out = []
    for r in P:
        q = np.array(r["pts"])
        if len(q) != 2 or not r["stroke"]:
            continue
        w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        if axis == "y" and h < 0.05 and w > 0.9 * (frame[2] - frame[0]) and frame[1] - 1 <= q[0, 1] <= frame[3] + 1:
            out.append(q[0, 1])
        if axis == "x" and w < 0.05 and h > 0.9 * (frame[3] - frame[1]) and frame[0] - 1 <= q[0, 0] <= frame[2] + 1:
            out.append(q[0, 0])
    return np.array(sorted(set(round(v, 2) for v in out)))


def calibrate(W, P, axis, box, parse=float, tick_box=None, snap=None):
    """Linear map value -> page coordinate from the labels inside box (centre of each label, snapped to the nearest
    drawn tick within 3 pt, or to the nearest coordinate in `snap`, e.g. grid lines).
    Returns (to_value, to_coord, residual_rms_in_value_units, n_labels)."""
    lab = []
    for w in W:
        cx, cy = 0.5 * (w["x0"] + w["x1"]), 0.5 * (w["y0"] + w["y1"])
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            try:
                lab.append((parse(w["t"]), cy if axis == "y" else cx))
            except ValueError:
                pass
    if tick_box is not None:
        tk = ticks(P, "h" if axis == "y" else "v", tick_box)
        if len(tk):
            lab = [(v, tk[np.argmin(abs(tk - c))] if np.min(abs(tk - c)) < 3 else c) for v, c in lab]
    if snap is not None and len(snap):
        lab = [(v, snap[np.argmin(abs(snap - c))] if np.min(abs(snap - c)) < 3 else c) for v, c in lab]
    v = np.array([a if not isinstance(a, dt.date) else days(a) for a, _ in lab], float); c = np.array([b for _, b in lab])
    A = np.vstack([v, np.ones_like(v)]).T; (k, b), *_ = np.linalg.lstsq(A, c, rcond=None)
    res = (c - (k * v + b)) / k
    return (lambda cc: (np.asarray(cc) - b) / k), (lambda vv: k * np.asarray(vv) + b), float(np.sqrt(np.mean(res ** 2))), len(v)


def markers(P, box, maxsize=6.0):
    """Small filled or stroked closed shapes inside box -> centroid and a style key."""
    out = []
    for r in P:
        q = np.array(r["pts"])
        if len(q) < 3:
            continue
        w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        if w > maxsize or h > maxsize or (w < 0.8 and h < 0.8):
            continue
        cx, cy = 0.5 * (q[:, 0].min() + q[:, 0].max()), 0.5 * (q[:, 1].min() + q[:, 1].max())
        if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            out.append(dict(x=cx, y=cy, key=(r["fill"], r["stroke"], len(q), round(w, 1), round(h, 1))))
    # the same marker is often drawn twice (fill + outline): merge coincident centroids with the same fill
    m = []
    for o in out:
        if not any(abs(o["x"] - p["x"]) < 0.3 and abs(o["y"] - p["y"]) < 0.3 for p in m):
            m.append(o)
    return m


def save_csv(name, header, rows, note):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write(f"# {note}\n# day 0 = {T0.isoformat()}\n" + ",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + "\n")


# ----------------------------------------------------------------------------------------------- vector series
def thick_line(p, box, sw_min=1.2, min_pts=6):
    P = page_svg(p)
    cand = [r for r in P if r["sw"] >= sw_min and len(r["pts"]) >= min_pts and all(box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1 for x, y in r["pts"])]
    cand.sort(key=lambda r: -len(r["pts"]))
    return np.array(cand[0]["pts"]), P


def fig_measured_month_chart(p, box, ylab_box, xlab_box, fig, quantity, unit):
    """Figs 12a, 12b (settlement, months on top axis) and 14 (pore pressure): the bold 'Measured' line."""
    pts, P = thick_line(p, box)
    W = words(p)
    yv, _, ry, ny = calibrate(W, P, "y", ylab_box, tick_box=(box[0] - 4, box[1] - 2, box[0] + 3, box[3] + 2))
    xv, _, rx, nx = calibrate(W, P, "x", xlab_box, tick_box=(box[0] - 2, box[1] - 4, box[2] + 2, box[3] + 4))
    t_mo, val = xv(pts[:, 0]), yv(pts[:, 1])
    REPORT[fig] = dict(n_points=len(pts), calib_rms_y=ry, calib_rms_x_months=rx, n_labels=(ny, nx),
                       pt_per_unit_y=float(abs(1 / (yv(1) - yv(0)))), pt_per_month=float(abs(1 / (xv(1) - xv(0)))))
    return t_mo, val


def fig4_centreline(p, frame, fig, dates, xlab_box, ylab_box):
    """Figs 4a/4b: settlement profiles across the section on 9 dates; centreline (x = 0) value of each date.
    frame = chart frame (x0, y0, x1, y1) in pt; xlab_box / ylab_box = boxes holding the tick labels only.
    Labels are snapped to the drawn grid lines. Settlement never decreases, so the sorted centreline values are in
    date order (checked: the first date is the smallest, and values are strictly increasing)."""
    P = page_svg(p); W = words(p)
    plot = frame
    xv, xc, rx, nx = calibrate(W, P, "x", xlab_box, parse=float, snap=gridlines(P, frame, "x"))
    yv, yc, ry, ny = calibrate(W, P, "y", ylab_box, parse=float, snap=gridlines(P, frame, "y"))
    # each date is one polyline spanning x = -9 ... +9 m (the measuring points); interpolate it at x = 0.
    # (Marker centroids are not used: their shapes are asymmetric and sit up to 2 mm off the line.)
    x0 = float(xc(0.0)); cl = []
    for r in P:
        q = np.array(r["pts"])
        if len(q) < 3 or not r["stroke"]:
            continue
        xm = xv(q[:, 0])
        if not (abs(xm.min() + 9) < 0.3 and abs(xm.max() - 9) < 0.3):
            continue
        if not np.all((q[:, 1] > plot[1]) & (q[:, 1] < plot[3])):
            continue
        for i in range(len(q) - 1):
            (xa, ya), (xb, yb) = q[i], q[i + 1]
            if min(xa, xb) <= x0 <= max(xa, xb) and xa != xb:
                cl.append(float(yv(ya + (x0 - xa) / (xb - xa) * (yb - ya))))
                break
    cl = sorted(cl)
    REPORT[fig] = dict(n_dates_found=len(cl), n_dates_expected=len(dates), calib_rms_mm=ry, calib_rms_x_m=rx, n_labels=(ny, nx),
                       pt_per_mm=float(abs(yc(1) - yc(0))))
    if len(cl) != len(dates):
        raise RuntimeError(f"{fig}: found {len(cl)} centreline values for {len(dates)} dates: {np.round(cl, 1)}")
    return [(d, days(d), v) for d, v in zip(dates, cl)]


def _grey(c):
    m = re.match(r"rgb\(([\d.]+)%", c or "")
    return float(m.group(1)) if m else None


def fig6_markers(P, box):
    """Data markers of Figs 6a/6b. Only STROKED shapes (stroke width >= 0.5 pt) are readings; unstroked small quads are
    the dashes of the dashed connecting lines. Closed shapes (squares, diamonds, triangles) are drawn as a filled path
    plus an outline path: merged by centroid. Crosses and asterisks are 2-point segments: grouped by centre; an
    asterisk has a vertical bar. Each arm runs from the marker centre outwards, so arms are grouped by their first
    point. Returns dicts with x, y (pt), cls ('n3'/'n4'/'x'/'ast') and stroke grey (%)."""
    shapes, segs = [], []
    for r in P:
        q = np.array(r["pts"])
        if len(q) < 2 or not r["stroke"] or r["sw"] < 0.5:
            continue
        w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        if w > 4.5 or h > 4.5:
            continue
        cx, cy = 0.5 * (q[:, 0].min() + q[:, 0].max()), 0.5 * (q[:, 1].min() + q[:, 1].max())
        if len(q) == 2:                                 # cross/asterisk arms radiate from the marker centre = 1st point
            cx, cy = q[0]
        if not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
            continue
        g = _grey(r["stroke"])
        if len(q) == 2:
            segs.append(dict(x=cx, y=cy, g=g, vert=w < 0.05))
        else:
            n = len(q) - (1 if np.allclose(q[0], q[-1]) else 0)
            shapes.append(dict(x=cx, y=cy, g=g, cls=f"n{n}", fill=_grey(r["fill"])))
    out = []
    for m in shapes:
        if not any(o["cls"] == m["cls"] and abs(o["x"] - m["x"]) < 0.5 and abs(o["y"] - m["y"]) < 0.5 for o in out):
            out.append(m)
    groups = []
    for sg in segs:
        for gr in groups:
            if abs(gr["x"] - sg["x"]) < 0.2 and abs(gr["y"] - sg["y"]) < 0.2 and gr["g"] == sg["g"]:
                gr["vert"] |= sg["vert"]; break
        else:
            groups.append(dict(sg))
    out += [dict(x=g["x"], y=g["y"], g=g["g"], cls="ast" if g["vert"] else "x", fill=None) for g in groups]
    return out


def fig6_piezometers(p, plot, fig, rules, split=dt.date(2000, 1, 1)):
    """Figs 6a/6b: pore-pressure readings on a date axis. rules: list of (predicate(marker), depth before `split`,
    depth after `split`): the gauges were re-installed deeper in 2000 and plotted with the same marker on a solid line."""
    P = page_svg(p); W = words(p)
    yv, _, ry, _ = calibrate(W, P, "y", (plot[0] - 14, plot[1] - 3, plot[0] - 1, plot[3] + 3),
                             tick_box=(plot[0] - 4, plot[1] - 2, plot[0] + 4, plot[3] + 2))
    xv, _, rx, _ = calibrate(W, P, "x", (plot[0] - 15, plot[3] + 1, plot[2] + 15, plot[3] + 14), parse=ddate)
    rows, unk = [], []
    for m in fig6_markers(P, (plot[0] - 1, plot[1] - 1, plot[2] + 1, plot[3] + 1)):
        d = float(xv(m["x"])); date = T0 + dt.timedelta(days=round(d))
        z = next(((zb if date < split else za) for pred, zb, za in rules if pred(m)), None)
        if z is None:
            unk.append((m["cls"], m["g"], round(d), round(float(yv(m["y"])), 1)))
            continue
        rows.append((z, round(d, 1), date.isoformat(), float(yv(m["y"]))))
    rows.sort()
    REPORT[fig] = dict(n_points=len(rows), unclassified=unk, series={str(k): int(sum(r[0] == k for r in rows)) for k in sorted(set(r[0] for r in rows))},
                       calib_rms_kPa=ry, calib_rms_days=rx)
    # initial (pre-fill) readings printed as numbers next to the y axis
    init = [(w["t"], 0.5 * (w["y0"] + w["y1"])) for w in W if plot[0] + 1 < w["x0"] < plot[0] + 15 and plot[1] < w["y0"] < plot[3] and w["t"].isdigit()]
    REPORT[fig]["initial_readings_printed_kPa"] = [int(t) for t, _ in init]
    REPORT[fig]["initial_readings_axis_value_kPa"] = [round(float(yv(y)), 1) for _, y in init]
    return rows


# ----------------------------------------------------------------------------------------------- raster series
def raster_axis(px, step):
    """Least-squares line through tick pixel positions px (evenly spaced by `step` value units from 0).
    Returns (value(pixel), rms residual in pixels)."""
    px = np.asarray(px, float); v = step * np.arange(len(px))
    k, b = np.polyfit(v, px, 1); rms = float(np.sqrt(np.mean((px - (k * v + b)) ** 2)))
    return (lambda p: (np.asarray(p, float) - b) / k), rms


def raster_lowest_curve(img, cols, rows, xticks, yticks, reject, fig, thr=140):
    """Centreline = the lowest curve on the chart. In each image column (cols, inclusive) inside rows, take the lowest
    pixel darker than thr (excluding the box `reject`, the printed end value), extend upwards through the connected
    stroke (grey < 230) and return the grey-weighted centroid of that stroke. The weighted centroid removes the bias of
    the lowest pixel, which sits on the bottom edge of the open-triangle markers (about +1.5 px = +5 mm).
    xticks: tick pixels, 60 days apart, first = 1.8.97; yticks: tick pixels, 50 mm apart, first = 0 mm."""
    a = np.asarray(Image.open(img).convert("L")).astype(float)
    tx, rx = raster_axis(xticks, 60.0); vy, ry = raster_axis(yticks, 50.0)
    out, prev, skipped = [], float(rows[0]), 0
    for x in range(cols[0], cols[1] + 1):
        # continuity: the centreline never rises, so search only from 2 px above the previous centroid downwards
        # (a lighter, anti-aliased CL column would otherwise hand the trace to the 4 m curve above it)
        lo = int(np.floor(prev)) - 2
        ys = [y for y in range(max(rows[0], lo), rows[1] + 1) if a[y, x] < thr and not (reject[0] <= x <= reject[2] and reject[1] <= y <= reject[3])]
        if not ys:
            ys = [y for y in range(max(rows[0], lo), min(rows[1], lo + 14) + 1) if a[y, x] < 200]   # faint column
        if not ys:
            skipped += 1
            continue
        yl = max(ys); y = yl
        while y - 1 >= rows[0] and a[y - 1, x] < 230:
            y -= 1
        seg = np.arange(y, yl + 2); w = np.clip(255 - a[seg, x], 0, None)
        c = float((seg * w).sum() / w.sum()); out.append((x, c)); prev = max(prev, c)
    out = np.array(out)
    t, v = tx(out[:, 0]), vy(out[:, 1])
    REPORT[fig] = dict(n_columns=len(out), n_skipped=skipped, first_col=int(out[0, 0]), last_col=int(out[-1, 0]),
                       days_per_px=float(tx(1) - tx(0)), mm_per_px=float(vy(1) - vy(0)),
                       tick_fit_rms_px=dict(x=rx, y=ry), n_ticks=dict(x=len(xticks), y=len(yticks)))
    return t, v


# ----------------------------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    dates4 = [ddate(s) for s in ("1.8.97", "22.8.97", "23.2.98", "21.8.98", "22.2.99", "24.8.99", "22.2.00", "23.8.00", "22.2.01")]

    # Fig 4b (PVD) and 4a (no drains): centreline settlement on 9 dates (vector)
    cl4b = fig4_centreline(13, (98.9, 158.9, 319.3, 418.6), "fig4b_pvd_profiles", dates4,
                          xlab_box=(90, 144, 325, 155), ylab_box=(80, 150, 96, 425))
    save_csv("pvd_settlement_cl_fig4b.csv", ["date", "day", "settlement_mm"], [(d.isoformat(), t, v) for d, t, v in cl4b],
             "Fig 4b, PVD section, station 35880, centreline; vector extraction")
    cl4a = None
    try:
        cl4a = fig4_centreline(12, (219.4, 358.6, 477.4, 531.8), "fig4a_nodrain_profiles", dates4,
                              xlab_box=(210, 342, 485, 352), ylab_box=(198, 352, 216, 537))
        save_csv("nodrain_settlement_cl_fig4a.csv", ["date", "day", "settlement_mm"], [(d.isoformat(), t, v) for d, t, v in cl4a],
                 "Fig 4a, no-drain section, centreline; vector extraction")
    except Exception as e:                              # noqa: BLE001
        REPORT["fig4a_nodrain_profiles"] = dict(error=str(e))

    # Figs 12a, 12b: measured centreline settlement, PVD section, months (vector)
    t12a, s12a = fig_measured_month_chart(29, (96.0, 445.0, 319.5, 620.0), (70, 436, 92, 622), (90, 424, 326, 436), "fig12a", "settlement", "mm")
    t12b, s12b = fig_measured_month_chart(30, (217.0, 168.0, 432.5, 377.0), (190, 164, 213, 382), (212, 152, 440, 164), "fig12b", "settlement", "mm")
    save_csv("pvd_settlement_cl_fig12.csv", ["month", "day", "settlement_mm"], [(float(t), float(T12 + t * MO), float(s)) for t, s in zip(t12a, s12a)],
             "Fig 12a 'Measured settlement', station 35880 cl, PVD section; vector extraction (Fig 12b is the same record); "
             "month 0 = 22.8.97 (day 21)")
    REPORT["fig12a_vs_fig12b_max_abs_mm"] = float(np.max(np.abs(np.interp(t12a, t12b, s12b) - s12a)))

    # Fig 14: measured pore pressure at 7 m, PVD section (vector)
    t14, u14 = fig_measured_month_chart(31, (90.7, 153.3, 294.7, 299.6), (68, 145, 88, 305), (85, 304, 300, 317), "fig14", "pwp", "kPa")
    save_csv("pvd_pwp_7m_fig14.csv", ["month", "day", "pwp_kPa"], [(float(t), float(T12 + t * MO), float(u)) for t, u in zip(t14, u14)],
             "Fig 14 'Measured PWP', station 35880, depth 7 m, PVD section; total pore pressure; vector extraction; "
             "month 0 = 22.8.97 (day 21), as Fig 12")

    # Fig 6b (PVD, station 35883, 0.5 m right of cl) and 6a (no drains, station 35837 cl): piezometers (vector markers)
    near = lambda g, v: g is not None and abs(g - v) < 1.0
    rules_b = [(lambda m: m["cls"] == "n4" and near(m["g"], 5.5), 2.2, 2.6),        # black diamond
               (lambda m: m["cls"] == "n4" and near(m["g"], 40.6), 7.2, 7.6),       # grey square
               (lambda m: m["cls"] == "n3" and near(m["g"], 10.5), 15.3, 15.3)]     # open triangle (fill 89%)
    pz_b = fig6_piezometers(16, (231.0, 480.0, 517.0, 671.0), "fig6b_pvd_piezometers", rules_b)
    save_csv("pvd_pwp_fig6b.csv", ["depth_m", "day", "date", "pwp_kPa"], pz_b,
             "Fig 6b, PVD section, station 35883 (0.5 m right of cl); total pore pressure; stroked vector markers; "
             "depths 2.6/7.6 m = re-installed gauges read from 2000 on")
    rules_a = [(lambda m: m["cls"] == "n4" and near(m["g"], 5.5), 2.0, 2.4),        # black diamond
               (lambda m: m["cls"] == "n4" and near(m["g"], 40.6), 4.0, 4.5),       # grey square
               (lambda m: m["cls"] == "n3" and near(m["g"], 29.7), 7.0, 7.0),       # open triangle
               (lambda m: m["cls"] == "x", 10.0, 10.5),                             # cross
               (lambda m: m["cls"] == "ast", 15.0, 15.0)]                           # asterisk
    pz_a = fig6_piezometers(16, (235.0, 180.0, 511.0, 330.0), "fig6a_nodrain_piezometers", rules_a)
    save_csv("nodrain_pwp_fig6a.csv", ["depth_m", "day", "date", "pwp_kPa"], pz_a,
             "Fig 6a, no-drain section, station 35837 cl; total pore pressure; stroked vector markers; "
             "depths 2.4/4.5/10.5 m = re-installed gauges read from 2000 on; 2.0 m gauge erratic")

    # Figs 5b (PVD) and 5a (no drains): settlement-time, raster (72 dpi); centreline = lowest curve.
    # Frames, ticks and end-value labels located by inspection of the extracted images (see README):
    #  5b: y axis = column 30 (column 31 = tick stubs), x ticks every ~11.68 px = 60 days from 1.8.97 (col 30) to
    #      13.3.01 (col 287); y ticks every ~16.8 px = 50 mm, 0 mm = row 26, 750 mm = row 278; '679' label in
    #      x 282-293, y 258-266.
    #  5a: y axis = column 34; x ticks 34 ... 290; 0 mm = row 28.5, 450 mm = row 198; '398' label in x 284-296, y 181-187.
    subprocess.run(["pdfimages", "-f", "14", "-l", "14", "-png", PDF, os.path.join(RAW, "img", "p14")], check=True)
    img5b, img5a = os.path.join(RAW, "img", "p14-001.png"), os.path.join(RAW, "img", "p14-000.png")
    xt5b = [30, 42, 53, 65, 77, 89, 100, 112, 124, 135, 147, 158.5, 170, 182, 193, 205, 217, 229, 240, 252, 264, 275, 287]
    yt5b = [26, 42.5, 59, 76, 93, 110, 127, 144, 160, 177, 194, 211, 228, 244.5, 261, 278]
    t5b, s5b = raster_lowest_curve(img5b, (32, 293), (26, 274), xt5b, yt5b, (282, 258, 293, 266), "fig5b_raster")
    save_csv("pvd_settlement_cl_fig5b.csv", ["day", "settlement_mm"], list(zip(t5b.tolist(), s5b.tolist())),
             "Fig 5b, PVD section, station 35880, CL; raster trace, one value per image column (~5.1 days); "
             "unreliable before ~day 30 (construction; ~50 mm per column)")
    xt5a = [34, 46, 57, 69, 81, 92, 104, 116, 127, 139, 150, 162, 174, 185, 197, 209, 220, 232, 244, 255, 267, 279, 290]
    yt5a = [28.5, 47, 66, 85, 104, 122, 141.5, 160, 179, 198]
    t5a, s5a = raster_lowest_curve(img5a, (36, 296), (29, 196), xt5a, yt5a, (284, 181, 296, 187), "fig5a_raster")
    save_csv("nodrain_settlement_cl_fig5a.csv", ["day", "settlement_mm"], list(zip(t5a.tolist(), s5a.tolist())),
             "Fig 5a, no-drain section, station 35840, CL; raster trace, one value per image column (~5.1 days); "
             "unreliable before ~day 30 (construction)")

    # cross-checks
    d4 = np.array([t for _, t, _ in cl4b]); v4 = np.array([v for _, _, v in cl4b])
    REPORT["check_fig5b_minus_fig4b_mm"] = {str(int(t)): round(float(np.interp(t, t5b, s5b) - v), 1) for t, v in zip(d4, v4)}
    if cl4a is not None:
        d4a = np.array([t for _, t, _ in cl4a]); v4a = np.array([v for _, _, v in cl4a])
        REPORT["check_fig5a_minus_fig4a_mm"] = {str(int(t)): round(float(np.interp(t, t5a, s5a) - v), 1) for t, v in zip(d4a, v4a)}
    d12 = T12 + np.array(t12a) * MO; d14 = T12 + np.array(t14) * MO
    REPORT["check_fig12_minus_fig4b_mm"] = {str(int(t)): round(float(np.interp(t, d12, s12a) - v), 1) for t, v in zip(d4, v4)
                                            if d12[0] <= t <= d12[-1]}
    # the same check with month 0 = 1.8.97 instead (shows why 22.8.97 is the right origin)
    REPORT["check_fig12_minus_fig4b_mm_if_month0_1.8.97"] = {str(int(t)): round(float(np.interp(t, np.array(t12a) * MO, s12a) - v), 1)
                                                            for t, v in zip(d4, v4) if t <= t12a[-1] * MO}
    REPORT["check_fig12_minus_fig5b_mm"] = {str(int(d)): round(float(s - np.interp(d, t5b, s5b)), 1) for d, s in zip(d12, s12a)}
    pz7 = [(d, u) for z, d, _, u in pz_b if abs(z - 7.2) < 0.01]
    if pz7:
        REPORT["check_fig14_minus_fig6b_7.2m_kPa"] = {str(int(d)): round(float(np.interp(d, d14, u14) - u), 1) for d, u in pz7 if d14[0] <= d <= d14[-1]}
        REPORT["check_fig14_minus_fig6b_7.2m_kPa_if_month0_1.8.97"] = {str(int(d)): round(float(np.interp(d, np.array(t14) * MO, u14) - u), 1)
                                                                       for d, u in pz7 if d <= t14[-1] * MO}
    json.dump(REPORT, open(os.path.join(OUT, "digitize_report.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(REPORT, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
