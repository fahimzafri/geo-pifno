#!/usr/bin/env bash
# 50-site calibration with the blocked likelihood-informed sampler (settings fixed on held-out sites 60/61):
# 32 chains x 6000 it (2000 burn); any site with max R-hat > 1.05 is rerun at 12000 it (4000 burn), first run kept.
# Order: fixed-day design (coverage benchmark), solver-reference MCMC on sites 3, 11, 12 (targeted design), targeted design.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i python -u"
S="--data data/consol.npz --sampler blocked --chains 32 --iters 6000 --burn 2000 --thin 10 --rerun_rhat 1.05 --rerun_iters 12000 --rerun_burn 4000"
[[ -f runs/calib/calibration_summary.json ]] || $RUN inverse.py $S --model runs/st2d_full/model.pt --device mps --cases 0-49 --design fixed --out runs/calib >> logs/calib.log 2>&1
[[ -f runs/calib_solver_ref/calibration_summary.json ]] || $RUN inverse.py $S --model solver --procs 8 --cases 3,11,12 --design targeted --design_cases 0-49 --out runs/calib_solver_ref >> logs/calib_solver_ref.log 2>&1
[[ -f runs/calib_targeted/calibration_summary.json ]] || $RUN inverse.py $S --model runs/st2d_full/model.pt --device mps --cases 0-49 --design targeted --design_cases 0-49 --out runs/calib_targeted >> logs/calib_targeted.log 2>&1
echo CALIB DONE
