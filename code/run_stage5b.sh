#!/usr/bin/env bash
# Replaces the tail of run_stage5.sh (from calib_merr on) and run_queue.sh: decision-balanced calibration
# (targeted design: true r_u spread around the 0.3 limit), NL back-analysis, then size sweep and idle-machine timing.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i python -u"
while pgrep -f "inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --out runs/calib" >/dev/null; do sleep 60; done
[[ -f runs/calib_targeted_merr/calibration_summary.json ]] || $RUN inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --design targeted --model_err --out runs/calib_targeted_merr > logs/calib_targeted_merr.log 2>&1
[[ -f runs/calib_targeted/calibration_summary.json ]]      || $RUN inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --design targeted --out runs/calib_targeted > logs/calib_targeted.log 2>&1
[[ -f runs/inverse_nl/summary.json ]] || $RUN inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --cases 0-9 --model_err --out runs/inverse_nl > logs/inverse_nl.log 2>&1
echo STAGE5 DONE
bash run_sweep.sh > logs/run_sweep.out 2>&1 || echo "SWEEP FAILED" >> logs/run_sweep.out
until grep -q "EXTRA DONE" logs/run_extra.out 2>/dev/null; do sleep 60; done
$RUN timing.py --out runs/timing > logs/timing.log 2>&1 || echo "TIMING FAILED" >> logs/timing.log
echo QUEUE DONE
