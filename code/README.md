# PI-FNO digital twin for soft-clay consolidation with PVDs

Physics-informed Fourier neural operator that maps
(permeability random field, drain layout with smear, staged load history) -> u(x, z, t),
plus Bayesian back-analysis of the permeability field from monitoring data.

## Files
| File | Purpose |
| --- | --- |
| `config.py` | Geometry, soil, drain and loading ranges (units: m, days, kPa) |
| `fields.py` | KL random fields for ln k, PVD layout + smear masks, staged load histories |
| `solver.py` | Implicit finite-volume reference solver (verified vs Terzaghi) + settlement |
| `physics.py` | Same discrete equation in PyTorch -> physics (PINO) residual loss |
| `fno.py` | 2-D FNO with hard drain boundary condition |
| `make_dataset.py` | Generate train/test data |
| `train.py` | Train FNO (`--lam_phys 0`) or PI-FNO; `--n_label` for label-scarce runs |
| `evaluate.py` | Errors (field, settlement, degree of consolidation), speed, figures |
| `inverse.py` | pCN MCMC back-analysis, settlement forecast, P(safe to place next stage) |
| `fno3d.py` | Space-time operators: Duhamel (linear), general, monotone (nonlinear); 3-D FNO or 2-D backbone |
| `train_st.py` | Train the Duhamel operator, evaluate on staged loads, compare with a 2-D FNO |
| `nl_solver.py` | Nonlinear large-strain reference solver (e-log sigma', e-log k, Picard) |
| `make_nl_dataset.py` | Nonlinear dataset (random Cc), parallel with `--workers` |
| `train_nl.py` | Train the monotone/general operator on nonlinear data |
| `inverse_nl.py` | Nonlinear back-analysis (ln k field and Cc), HMC; `--model_err` adds the held-out surrogate error to the likelihood |
| `nl_ru_predictive.py` | Posterior predictive of r_u with the held-out surrogate r_u error (`python nl_ru_predictive.py runs/inverse_nl_merr`) |
| `diag_nl_truth.py` | Misfit at the true inputs vs posterior draws (`python diag_nl_truth.py runs/inverse_nl_merr`) |
| `device.py` | Picks MPS / CUDA / CPU with a complex-FFT self-test |
| `check_mac.py` | Benchmarks every model on MPS vs CPU |
| `run_mac.sh` | Whole pipeline on a Mac (`STEP=setup|linear|nl|all`) |

## Field case histories
Both use the same protocol: a site-specific Duhamel operator trained on the site geometry, then blind forecasts from the
readings up to day T with five discrepancy likelihoods (none, white noise, GP, secondary compression, secondary
compression + GP), compared with Asaoka's and the hyperbolic method.

| Site | Code | Data and assumptions | Run |
| --- | --- | --- | --- |
| Chittagong container yard, Bangladesh (PVD, 13 settlement plates; Dhar et al. 2011) | `field/chittagong.py` | `../field_data/chittagong/` | `bash run_field.sh` |
| Haarajoki test embankment, Finland (sections with and without PVDs, 22 m of clay; Lojander & Vepsäläinen 2001, Hernvall 2021) | `field/haarajoki.py` | `../field_data/haarajoki/` | `bash run_haarajoki.sh`, then `bash run_haarajoki_redo.sh` |

The Haarajoki records are digitized from the published figures by `field/haarajoki_digitize.py` and
`field/haarajoki_digitize_hernvall.py` (vector paths read with `field/svgpaths.py`); the digitized values are already in
`../field_data/haarajoki/processed/`, so the digitizers only need to be rerun to check them.

## Quick start on a Mac (recommended)
```bash
cd code
bash run_mac.sh              # setup + check + linear + nonlinear; skips finished steps
STEP=linear bash run_mac.sh  # or one part at a time
```
Then build the paper: `python ../paper/make_figures.py --runs runs && python ../paper/fill_results.py`.

## Manual commands (any machine)
```bash
pip install torch numpy scipy matplotlib
python make_dataset.py --n_train 1000 --n_test 200 --out data/consol.npz
python train.py --data data/consol.npz --epochs 100 --lam_phys 0   --out runs/fno_full
python train.py --data data/consol.npz --epochs 100 --lam_phys 0.1 --out runs/pifno_full
python train.py --data data/consol.npz --epochs 100 --lam_phys 0   --n_label 100 --out runs/fno_100
python train.py --data data/consol.npz --epochs 100 --lam_phys 0.1 --n_label 100 --out runs/pifno_100
python evaluate.py --data data/consol.npz --runs runs/fno_full runs/pifno_full runs/fno_100 runs/pifno_100 --out runs/eval
python inverse.py  --data data/consol.npz --model runs/pifno_full/model.pt --case 0 --t_obs 120 --out runs/inverse
```

## Notes
- The physics residual equals the solver's discrete equation, so the reference solution has ~0 residual.
- `inverse.py` generates its "field data" with the solver, not the network, so surrogate error is tested.
- Not yet included: well resistance, vacuum loading and 3-D unit cells.
