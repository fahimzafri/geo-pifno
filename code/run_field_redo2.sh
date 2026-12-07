#!/usr/bin/env bash
# 2026-12-06 (rerun everything unconverged on the idle CPU): GPU is saturated by the calibration, CPU ~80% idle.
# Field rows still failing R-hat<=1.05/ESS>=200 after the 9000-it redo (none 2, white 1, creep 4) rerun blocked 16 x 27000.
cd "$(dirname "$0")"; source .venv/bin/activate
go() { V=$1; TH=$2
  grep -q "FIELD REDO2 $V DONE" logs/redo.out 2>/dev/null && return
  caffeinate -i nice -n 10 python -u field/chittagong.py analyse --model runs/site_chittagong_st2d/model.pt --T 5 10 20 --model_err --discrepancy $V \
    --sampler blocked --chains 16 --iters 27000 --burn 9000 --thin 10 --threads $TH --redo_unconverged --out runs/field_$V >> logs/field_${V}_redo2.log 2>&1 \
    && echo "FIELD REDO2 $V DONE" >> logs/redo.out; }
go creep 4 & go none 2 & go white 2 & wait
