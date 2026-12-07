#!/usr/bin/env bash
# Haarajoki rows that missed R-hat <= 1.05 / ESS >= 200 (PVD, T = 753: none, creep,
# creep_gp) rerun with 3x longer chains (16 x 9000, burn 3000, thin 10). Earlier results kept in field_results_pre_redo.json.
cd "$(dirname "$0")"; source .venv/bin/activate
go() { V=$1
  grep -q "HAARAJOKI REDO pvd $V DONE" logs/redo.out 2>/dev/null && return
  caffeinate -i nice -n 10 python -u field/haarajoki.py analyse --section pvd --model runs/site_haarajoki_pvd_st2d/model.pt \
    --data data/site_haarajoki_pvd.npz --model_err --discrepancy $V --threads 2 --iters 9000 --burn 3000 --thin 10 \
    --redo_unconverged --out runs/field_haarajoki_pvd_$V >> logs/field_haarajoki_pvd_${V}_redo.log 2>&1 \
    && echo "HAARAJOKI REDO pvd $V DONE" >> logs/redo.out; }
go none & go creep & go creep_gp & wait
echo "HAARAJOKI REDO DONE" >> logs/redo.out
