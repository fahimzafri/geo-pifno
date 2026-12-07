# geo-pifno

Structure-preserving neural operators for probabilistic back-analysis of soft clay consolidation with
prefabricated vertical drains under staged construction.

Author: Fahim Zafri, Department of Civil Engineering, Bangladesh University of Engineering and Technology (BUET).

## Contents
| Path | What it is |
| --- | --- |
| `code/` | Reference finite-volume solvers (linear and large-strain), random-field and drain-layout generators, neural operators (FNO, PI-FNO, Duhamel, monotone, DeepONet, U-Net baselines), training, evaluation, hyperparameter search, MCMC samplers (blocked likelihood-informed, preconditioned HMC) and the back-analysis / calibration studies. See `code/README.md`. |
| `code/field/chittagong.py` | Field case history (Chittagong container yard): site-specific operator and blind forecasts with five discrepancy models. |
| `code/tests/` | Solver verification tests (`pytest`). |
| `field_data/chittagong/` | Processed settlement-plate data and modelling assumptions for the field case. |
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
Settlement records are from Dhar, A.S., Siddique, A., Ameen, S.F., 2011. Ground improvement using pre-loading with
prefabricated vertical drains. Int. J. Geoeng. Case Hist. 2(2), 86–104. https://doi.org/10.4417/IJGCH-02-02-01

## License
MIT (see `LICENSE`). The field data remain the property of their original authors; cite Dhar et al. (2011).
