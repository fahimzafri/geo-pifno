#!/usr/bin/env bash
# Wait for the linear 2-D chain and the NL/OOD data, then run stage 5, the size sweep, and (last, idle) timing.
cd "$(dirname "$0")"
until grep -q "LIN2D DONE" logs/run_lin2d.out 2>/dev/null && [[ -f data/ood/thetav3.npz ]]; do sleep 60; done
bash run_stage5.sh > logs/run_stage5.out 2>&1 || echo "STAGE5 FAILED" >> logs/run_stage5.out
bash run_sweep.sh  > logs/run_sweep.out 2>&1  || echo "SWEEP FAILED" >> logs/run_sweep.out
source .venv/bin/activate
caffeinate -i python -u timing.py --out runs/timing > logs/timing.log 2>&1 || echo "TIMING FAILED" >> logs/timing.log
echo QUEUE DONE >> logs/run_queue.out
