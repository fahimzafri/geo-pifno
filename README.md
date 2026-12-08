# geo-pifno

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24945655.svg)](https://doi.org/10.5281/zenodo.24945655)

Structure-preserving neural operators for probabilistic back-analysis of soft clay consolidation with
prefabricated vertical drains under staged construction.

Author: Fahim Zafri, Department of Civil Engineering, Bangladesh University of Engineering and Technology (BUET), Dhaka, Bangladesh ([ORCID 0009-0007-4419-3325](https://orcid.org/0009-0007-4419-3325), [fahimzafri.com](https://fahimzafri.com)).

## Contents
| Path | What it is |
| --- | --- |
| `code/` | Reference finite-volume solvers (linear and large-strain), random-field and drain-layout generators, neural operators (FNO, PI-FNO, Duhamel, monotone, DeepONet, U-Net baselines), training, evaluation, hyperparameter search, MCMC samplers (blocked likelihood-informed, preconditioned HMC) and the back-analysis / calibration studies. See `code/README.md`. |
| `code/field/chittagong.py` | Field case history (Chittagong container yard): site-specific operator and blind forecasts with five discrepancy models. |
| `code/field/haarajoki.py` | Second field case history (Haarajoki test embankment, Finland): drained and undrained sections, depth-varying embankment load, same forecast protocol. Digitizers: `haarajoki_digitize.py`, `haarajoki_digitize_hernvall.py`. |
| `code/tests/` | Solver verification tests (`pytest`). |
| `field_data/chittagong/` | Processed settlement-plate data and modelling assumptions for the Chittagong case. |
| `field_data/haarajoki/` | Digitized settlement and pore-pressure records, digitization report and modelling assumptions for the Haarajoki case. |
| `paper/fill_results.py` | Builds every table and number used in the manuscript from the run outputs in `code/runs/`. |
| `paper/make_figures.py`, `paper/fig_rank_hist.py` | Figure scripts. |
| `results_pilot/` | Early pilot outputs. |

## Quick start
```bash
cd code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests                      # solver verification
python make_dataset.py --help     # generate training/test data
```
Generated data (`code/data/`) and run outputs (`code/runs/`) are not stored in the repository; the scripts regenerate them.

## Field data
- **Chittagong.** Settlement records are from Dhar, A.S., Siddique, A., Ameen, S.F., 2011. Ground improvement using
  pre-loading with prefabricated vertical drains. Int. J. Geoeng. Case Hist. 2(2), 86–104.
  https://doi.org/10.4417/IJGCH-02-02-01
- **Haarajoki.** Settlement and pore-pressure records were digitized from Lojander, M., Vepsäläinen, P., 2001.
  Haarajoen koepenkereen painumalaskentakilpailu. Finnra Reports 54/2001, Finnish Road Administration, Helsinki, and
  the long-term no-drain settlement from Hernvall, H., 2021. Changes in undrained shear strength as a function of time
  under embankments. BIG report A2017:14, Chalmers University of Technology. See `field_data/haarajoki/README.md`.

## License
MIT (see `LICENSE`). The field data remain the property of their original authors; cite Dhar et al. (2011), Lojander and Vepsäläinen
(2001) and Hernvall (2021) as appropriate.
