# Chittagong Port "Port Park" container yard: PVD + surcharge preload

**Source:** Dhar, A.S., Siddique, A., Ameen, S.F. (2011). Ground improvement using pre-loading with prefabricated vertical drains. *Int. J. Geoengineering Case Histories* 2(2):86–104. doi:10.4417/IJGCH-02-02-01. Open access (ISSMGE).

**Raw files (not redistributed here):** the paper and its data file `IJGCH_2_2_1.xls` (tabulated values behind Figures 3–9, 13 and 14) are available open access from the article page https://geocasehistoriesjournal.org/issues/volume-2-2/ground-improvement-using-pre-loading-with-prefabricated-vertical-drains . Place the xls in `field_data/chittagong/raw/` to regenerate `processed/plates.csv`; without it, `code/field/chittagong.py` reads `processed/plates.csv`, which holds the same values unchanged.

**Permission:** the data are published open access as the paper's supplementary file. Cite the paper as the data source. If raw records beyond the published ones are obtained from the authors, record the permission here.

**Provenance of the settlement data used (sheet "Figure 13"):**
- Paper: Dhar, Siddique & Ameen (2011), Figure 13 "Ground settlements with time".
- Form: tabulated readings as published by the journal, not digitised by us. Times are whole days after the surcharge reached full height, and settlements are whole millimetres, which is consistent with original level-survey records.
- Processing: `code/field/chittagong.py load` reads the sheet unchanged into `processed/plates.csv`. No values are edited, smoothed or removed.

**What the data contain:**
- Daily settlement of 13 plates (SP1–SP12 and SP22; SP4 is in the xls but not in the legend of the paper's Fig. 13) for 37–52 days after the 3.0 m surcharge reached full height (Fig. 13). Day 0 already includes the settlement during the 10–12 days of fill placement.
- Laboratory k_v, k_h, c_v and c_h against stress (Figs. 7–9), an e–log p curve (Fig. 6), and SPT and index data.
- No piezometers.

**Known data issues (left unchanged):**
- SP7 reads 261 mm on day 19 and 232 mm on day 20. This is probably a reading or recording error; it is handled through the noise model, not by editing.
- Several plates have gaps (NaN).
