#!/usr/bin/env bash
# Field case: site operator, then blind-forecast back-analysis under four discrepancy models (in parallel).
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i python -u"
[[ -f runs/site_chittagong_st2d/results.json ]] || $RUN train_st.py --data data/site_chittagong.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 --epochs 100 --lam_phys 0.1 --device mps --out runs/site_chittagong_st2d > logs/site_chittagong_st2d.log 2>&1
for V in none white gp creep; do
  [[ -f runs/field_$V/field_summary.json ]] || $RUN field/chittagong.py analyse --model runs/site_chittagong_st2d/model.pt --T 5 10 20 --model_err --discrepancy $V --threads 2 --out runs/field_$V > logs/field_$V.log 2>&1 &
done
wait
echo FIELD DONE
