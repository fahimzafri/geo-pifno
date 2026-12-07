"""Read stroked/filled vector paths from a page SVG written by `pdftocairo -svg` (poppler).

Returns one record per <path> outside <defs>: points in page coordinates (pt, y downwards), stroke width, colours.
Only M/L/Z/C path commands occur in these charts; for C the end point is kept.
"""
import re
import xml.etree.ElementTree as ET

NS = "{http://www.w3.org/2000/svg}"


def _matrix(tr):
    if not tr:
        return (1, 0, 0, 1, 0, 0)
    m = re.match(r"matrix\(([^)]*)\)", tr)
    if m:
        return tuple(float(v) for v in re.split(r"[ ,]+", m.group(1).strip()))
    raise ValueError(tr)


def _mul(a, b):                          # a then b? returns a*b (apply b first)
    return (a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1], a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
            a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5])


def _pts(d):
    toks = re.findall(r"[MLCZmlcz]|-?\d*\.?\d+(?:e-?\d+)?", d)
    out, sub, i, cmd = [], [], 0, None
    while i < len(toks):
        t = toks[i]
        if t in "MLCZmlcz":
            cmd = t; i += 1
            if cmd in "Zz":
                if sub:
                    out.append(sub); sub = []
            continue
        n = 6 if cmd == "C" else 2
        v = [float(x) for x in toks[i:i + n]]; i += n
        if cmd == "M" and sub:
            out.append(sub); sub = []
        sub.append((v[-2], v[-1]))
    if sub:
        out.append(sub)
    return out


def paths(svg_file, follow_sources=False):
    """follow_sources=True also draws <use> references to non-glyph groups kept in <defs> (poppler writes embedded
    PDF forms, e.g. figures pasted into a report, as `source-*` groups). Off by default: earlier outputs unchanged."""
    root = ET.parse(svg_file).getroot(); recs = []
    XL = "{http://www.w3.org/1999/xlink}href"
    ids = {e.get("id"): e for e in root.iter() if e.get("id")} if follow_sources else {}

    def walk(el, M):
        if el.tag == NS + "defs":
            return
        M2 = _mul(M, _matrix(el.get("transform")))
        if follow_sources and el.tag == NS + "use" and (el.get(XL) or "").startswith("#source"):
            M3 = _mul(M2, (1, 0, 0, 1, float(el.get("x", 0)), float(el.get("y", 0))))
            for ch in ids[el.get(XL)[1:]]:
                walk(ch, M3)
            return
        if el.tag == NS + "path":
            for sub in _pts(el.get("d", "")):
                P = [(M2[0] * x + M2[2] * y + M2[4], M2[1] * x + M2[3] * y + M2[5]) for x, y in sub]
                recs.append(dict(pts=P, sw=float(el.get("stroke-width", "0") or 0) * (abs(M2[0] * M2[3] - M2[1] * M2[2]) ** 0.5),
                                 stroke=el.get("stroke"), fill=el.get("fill"), dash=el.get("stroke-dasharray")))
        for ch in el:
            walk(ch, M2)
    walk(root, (1, 0, 0, 1, 0, 0))
    return recs


def texts(svg_file):
    """Glyph uses are not decodable to characters here; text is read with pdftotext -bbox instead."""
    raise NotImplementedError
