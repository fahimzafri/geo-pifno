# Haarajoki test embankment (Finland, 1997): digitized monitoring records

## Sources
- **LV2001**: Lojander, M. & Vepsäläinen, P. (2001). *Haarajoen koepenkereen painumalaskentakilpailu* (Haarajoki test
  embankment settlement-prediction competition). Finnra Reports 54/2001, Finnish Road Administration, Helsinki.
  ISBN 951-726-803-3. File: `raw/3200700haarajoenkoepenkpain.pdf` (60 pages). Page numbers below are PDF pages.
  The printed page number is the PDF page minus 1.
- Yildiz, A., Karstunen, M. & Krenn, H. (2009). Effect of anisotropy and destructuration on behavior of Haarajoki test
  embankment. *Int. J. Geomech.* 9(4):153–168, doi:10.1061/(ASCE)1532-3641(2009)9:4(153). Open accepted manuscript:
  strathprints.strath.ac.uk/13496. It is used for the drain properties and layer parameters (see `ASSUMPTIONS.md`),
  not for any data.
- Amavasai, A. (2015). *Numerical analysis of embankments on soft soil: Haarajoki test embankment*. MSc thesis
  2015:37, Chalmers University of Technology. It models the no-drain half only. Used for the layer parameters and the
  instrument installation notes.
- Hernvall, H. (2021). *Changes in undrained shear strength as a function of time under embankments*. Final report, BIG (Branschsamverkan i grunden) project A2017:14,
  Chalmers University of Technology, Gothenburg; ISBN 978-91-986926-5-5 (hosted by Trafikverket). Chapter 2 describes the Haarajoki site, and
  Fig 5.1 (PDF p27, vector) plots measured no-drain centreline settlement to day 3906 (11.4.2008). Digitized by
  `code/field/haarajoki_digitize_hernvall.py` (see the figure-to-file map and Caveat 6).
- The source PDFs are not included in this repository (copyright). To rerun the digitizers, download them and place
  them as follows:
  - LV2001: https://julkaisut.vayla.fi/pdf/3200700haarajoenkoepenkpain.pdf -> `raw/3200700haarajoenkoepenkpain.pdf`
  - Hernvall (2021): https://fudinfo.trafikverket.se/fudinfoexternwebb/Publikationer/Publikationer_007501_007600/Publikation_007509/BIG%20rapport%20A2017-14%20Changes%20in%20soft%20soil.pdf
    -> `literature/hernvall_dl/Hernvall2021_BIG_A2017-14.pdf`

  The digitized values in `processed/` are all that the analysis (`code/field/haarajoki.py`) needs.

Digitizer: `code/field/haarajoki_digitize.py`, which needs poppler (`pdftocairo`, `pdftotext`, `pdfimages`).
It writes `processed/*.csv` and `processed/digitize_report.json`, which holds the calibration residuals and all
cross-checks quoted below.

## Construction and monitoring timeline (LV2001 p11, p8)
| Date | Event |
|---|---|
| before 28.7.1997 | Work platforms built. A 0.4 m crushed layer was spread, then the instruments were installed (in the drained half, after the drains). |
| 28.7–30.7.1997 | Strip drains installed in the drained half. |
| 31.7.1997 | First measurements. Readings were daily during construction and weekly from 8.8.1997. |
| 11.8–22.8.1997 | Fill raised in 0.5 m lifts, 2 days per lift, to 2.9 m in total. Fill is gravel, 20.7 kN/m³. |
| 25.8.1997 | Settlement control points placed on the embankment top. |
| about 1999 | Piezometers stopped working at about 2 years (LV2001 §4.6). |
| autumn 2000 | 5 new piezometers installed through the embankment (LV2001 §4.6). |

Yildiz et al. (2009) model a 5-day foundation layer and give a 35-day construction period. The report's own dates
above are used here.

## Day 0 and time origins
- **Day 0 = 1.8.1997** in all CSVs. This is the first tick of the date axes of Figs 4 and 5, one day after the first
  measurement (31.7.1997).
- **Figs 12a/12b and 14 ("months") start at 22.8.1997, the end of construction (day 21).** Two checks support this:
  - Fig 12 minus Fig 4b on the same dates is -4.1, +1.5 and -2.3 mm with month 0 = 22.8.97, but +5.7 to +68 mm with
    month 0 = 1.8.97.
  - Fig 14 minus the Fig 6b 7.2 m markers is within ±0.9 kPa with month 0 = 22.8.97, but up to 16.5 kPa with
    month 0 = 1.8.97.
  
  In the CSVs: day = 21 + month × 30.44.

## Settlement zero reference
- **Figs 4a/4b, 5a/5b and 12 share one settlement zero.** After day 206, Fig 5b minus Fig 4b is -2.5 to +1.8 mm and
  Fig 5a minus Fig 4a is -1.0 to +0.6 mm. Fig 12 minus Fig 4b is within ±4.1 mm. There is no constant offset between
  the figures.
- **The first Fig 4 profile ("1.8.97") reads 25.9 mm (PVD) and 22.0 mm (no drains) on the centreline**, although
  filling began only on 11.8.97. Fig 5b instead shows about 0 at its first point.
- So the 1.8.97 profile is not the zero reading. It probably contains early settlement under the 0.4 m platform after
  drain installation, but the report does not say. The early readings (days 0–21) are therefore uncertain by about
  ±25 mm. They are not used as data until this is resolved (ASSUMPTIONS item 10).

## Figure-to-file map
| File | Figure (PDF page) | Section / instrument | Method | n |
|---|---|---|---|---|
| `pvd_settlement_cl_fig4b.csv` | Fig 4b (p13) | PVD, station 35880, centreline; 9 dates 1.8.97–22.2.01 | vector: each date's profile polyline interpolated at x = 0 | 9 |
| `nodrain_settlement_cl_fig4a.csv` | Fig 4a (p12) | no drains, station 35840, centreline; same dates | vector, as 4b | 9 |
| `pvd_settlement_cl_fig12.csv` | Fig 12a (p29); 12b (p30) is the same record | PVD 35880 cl, "Measured settlement", 0–24 months | vector polyline | 13 |
| `pvd_settlement_cl_fig5b.csv` | Fig 5b (p14) | PVD 35880 CL, 1.8.97–13.3.01 | raster (72 dpi), one value per image column | 261 |
| `nodrain_settlement_cl_fig5a.csv` | Fig 5a (p14) | no drains 35840 CL | raster, as 5b | 255 |
| `pvd_pwp_7m_fig14.csv` | Fig 14 (p31) | PVD, "Measured PWP" at 7 m, 0–21 months; total pore pressure | vector polyline | 13 |
| `pvd_pwp_fig6b.csv` | Fig 6b (p16) | PVD, station 35883 (0.5 m right of cl); 2.2, 7.2, 15.3 m; new gauges 2.6, 7.6 m from autumn 2000 | vector markers | 49 |
| `nodrain_settlement_cl_hernvall_fig51.csv` | Hernvall (2021) Fig 5.1a/b (p27) | no drains, centreline, "Settlements" (measured), days 10–3906 | vector markers (embedded form; `svgpaths.paths(follow_sources=True)`) | 20 |
| `nodrain_pwp_fig6a.csv` | Fig 6a (p16) | no drains, station 35837 cl; 2.0, 4.0, 7.0, 10.0, 15.0 m; new gauges 2.4, 4.5, 10.5 m | vector markers | 82 |

**Primary settlement series** for the analysis are the vector readings:
- Fig 12 (days 21–751);
- Fig 4b beyond day 751 (days 935, 1118, 1301).

The Fig 5b trace is denser, but its columns interpolate between about 20 plotted readings, so they are not independent
observations. It is used only as a cross-check and as the alternative series. The no-drain series (Figs 4a, 5a, 6a) is
the control.

## Digitizing method and error
**Vector figures** are read exactly from the PDF drawing commands. Axes are calibrated by least squares from the tick
labels (`pdftotext -bbox`), each snapped to its drawn tick mark or grid line. Calibration rms, from
`digitize_report.json`:

| Figure | y rms | x rms |
|---|---|---|
| Fig 4a | 0.49 mm | 0.016 m |
| Fig 4b | 0.48 mm | 0.016 m |
| Fig 12a | 0.17 mm | 0.019 month |
| Fig 12b | 2.0 mm | 0.021 month |
| Fig 14 | 0.01 kPa | below 0.001 month |
| Fig 6a | 0.19 kPa | 0.68 day |
| Fig 6b | 0.15 kPa | 0.68 day |

Notes on the vector figures:
- Fig 12a and Fig 12b, drawn separately, differ by up to 6.0 mm.
- In Fig 6, the first markers sit on the y axis (days 5–7), so marker dates are uncertain by about ±2 days.
- In Fig 6, readings are the **stroked** markers only. Unstroked small quads are the dashes of the dashed lines.
- Depth is assigned from marker style plus date: gauges read after 1.1.2000 are the new autumn-2000 instruments.
- The no-drain 2.0 m gauge is erratic (102.8 kPa on day 141, then 38.8 kPa on day 208) and is not used.

**Raster figures (Figs 5a, 5b)** are 72-dpi images. Axes come from linear fits to the tick pixels: 23 date ticks
60 days apart, and mm ticks 50 mm apart (fit rms 0.23–0.28 px). Resolution:
- 5.14 days and 2.97 mm per pixel (Fig 5b);
- 5.15 days and 2.66 mm per pixel (Fig 5a).

The trace takes, in each image column, the grey-weighted centroid of the lowest dark stroke:
- The search window allows no rise of more than 2 px against the previous column, so the trace cannot jump to the
  4 m curve.
- The printed end values ('679', '398') are masked.
- The lowest pixel alone would read about 5 mm deep at every marker (bottom edge of the open triangles).

Raster error:
- From day 52 to 751, Fig 5b minus Fig 12 is -7.2 to +3.2 mm. On the Fig 4b dates after day 206 it is -2.5 to
  +1.8 mm.
- During construction the curve falls about 50 mm per pixel column: day 21 is +35 mm, day 35 is +13.5 mm.
  **The raster trace is not usable before about day 50.**

## Caveats
1. **"633 mm in two years" (LV2001 abstract, p4–5) is a three-year value.**
   - §4.6 (p35) gives 37.2 cm (no drains) and 63.3 cm (PVD) *in three years*. These equal the Fig 4a/4b centreline on
     23.8.00 (372.8 and 633.2 mm).
   - The two-year values in the text (p12: 31.6 and 53.0 cm) equal Fig 4a/4b on 24.8.99 (316.2 and 530.1 mm).
2. **Excess pore pressure persists.** In the PVD section the 7.2 m gauge stays 5.5 kPa above its first reading after
   day 300 (77.2–78.3 against 72.3 kPa), and the 2.2 m gauge 9.2 kPa above. The 15.3 m gauge, just below the 15 m
   drain tips, falls 1.8 kPa below its first reading. The report confirms excess pore pressure still observed (§4.6).
3. **The pore-pressure response to loading is much smaller than the applied stress.**

   | Gauge (Fig 6b, PVD) | Peak rise | Δσ_z (2-D elastic) | Ratio |
   |---|---|---|---|
   | 2.2 m | 12.1 kPa | 59.0 kPa | 0.21 |
   | 7.2 m | 18.7 kPa | 47.1 kPa | 0.40 |
   | 15.3 m | 24.2 kPa | 30.0 kPa | 0.80 |

   The gauges were set at the centre of a square of four drains (Amavasai 2015, App. A.2). Readings are total pore
   pressure. Excess = reading minus the first (pre-fill) reading: the printed initial values are 18 / 72 / 159 kPa,
   and the digitized first markers are 18.2 / 72.3 / 159.3 kPa.
4. **The new gauges (2.6 and 7.6 m, autumn 2000)** were installed through the embankment and their depth datum is not
   stated. Their readings (21–23 and 75 kPa) are therefore not converted to excess pore pressure.
5. **Settlement had not ended** at 13.3.01 (Fig 4b centreline: 591.6 mm on 22.2.00 and 680.2 mm on 22.2.01, i.e. 88.6 mm in the last year). LV2001 §4.6 attributes
   this to continuing primary consolidation plus creep (C_αε up to 1–2 %).
6. **The no-drain section is probably affected by the drained half** (Hernvall 2021 §2.2, citing the longitudinal
   settlement profiles in LV2001). Its settlements are "probably slightly larger" than for an embankment with no drains
   at all, so the control is not a clean 1-D case. Hernvall (2021) reports about 400 mm (no drains) and a bit over
   700 mm (PVD) four years after construction, and, from the latest readings, a degree of consolidation "just over 40%"
   after about 10 years in the no-drain section (Fig 5.1, last marker on day 3906).

   **Hernvall Fig 5.1 digitizing.** Tick calibration rms 0.01 mm and 0.08 days. Panel b (log time axis) gives the same
   20 markers as panel a, within 0.3 days. The figure's time origin is not stated. Its markers fall on the LV2001
   Fig 4a reading dates (within 3.4 days, same settlement within 2.2 mm) when its day 0 is 1.8.1997, so no shift is
   applied. A least-squares shift against Figs 4a/5a gives -3 days (rms 1.1 mm against 1.7 mm unshifted); a 21-day
   shift (end of construction) gives 8.3 mm and is ruled out. Records beyond LV2001: 411.7 mm on day 1483
   (23.8.2001), 462.9 mm on day 1825 (31.7.2002) and 616.6 mm on day 3906 (11.4.2008).
7. **Construction details differ between sources.** Hernvall (2021) gives a 0.5 m platform left for 20 days and 35 days
   of construction, as do Yildiz et al. (2009); LV2001 gives 0.4 m and fill dates 11.8–22.8.97. LV2001 is the primary
   source and is used here.
