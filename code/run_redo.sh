#!/usr/bin/env bash
# Final pass (2026-12-05): rerun everything that missed the convergence gate (R-hat <= 1.05 and ESS >= 200).
# Gate unchanged; only chain length grows. Old results are kept (site_XXX_pre_redo.json, field_results_pre_redo.json).
# Field redo finished 2026-12-06 (see logs/redo.out). 2026-12-06: fixed-day redo now runs at the same time as
# the targeted calibration instead of after it (CPU was idle; both share the GPU).
#  - fixed-day calibration (blocked sampler, 14 sites failed even at 12000 it): redone with HMC 32 x 3000, the per-site JSON
#    records which sampler produced it.
#  - targeted calibration: after its first pass, sites still failing after the 3000-it rerun are redone with HMC 32 x 6000.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i nice -n 5 python -u"
H="--data data/consol.npz --sampler hmc --n_leap 8 --chains 32 --thin 5 --model runs/st2d_full/model.pt --device mps --cases 0-49"
fixed_redo() {
  grep -q "FIXED REDO DONE" logs/redo.out 2>/dev/null && return
  [[ -f runs/calib/calibration_summary_pre_redo.json ]] || cp runs/calib/calibration_summary.json runs/calib/calibration_summary_pre_redo.json
  $RUN inverse.py $H --iters 1500 --burn 500 --redo_iters 3000 --redo_burn 1000 --t_obs 120 --t_decide 180 --design fixed --out runs/calib >> logs/calib_fixed_redo.log 2>&1 \
    && echo "FIXED REDO DONE" >> logs/redo.out; }
targeted_redo() {
  grep -q "TARGETED REDO DONE" logs/redo.out 2>/dev/null && return
  while [[ ! -f runs/calib_targeted/calibration_summary.json ]] || pgrep -f "out runs/calib_targeted( |$)" >/dev/null; do sleep 120; done
  [[ -f runs/calib_targeted/calibration_summary_pre_redo.json ]] || cp runs/calib_targeted/calibration_summary.json runs/calib_targeted/calibration_summary_pre_redo.json
  $RUN inverse.py $H --iters 1500 --burn 500 --redo_iters 6000 --redo_burn 2000 --design targeted --design_cases 0-49 --out runs/calib_targeted >> logs/calib_targeted_redo.log 2>&1 \
    && echo "TARGETED REDO DONE" >> logs/redo.out; }
fixed_redo & targeted_redo & wait
echo "ALL REDO DONE" >> logs/redo.out
