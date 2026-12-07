#!/usr/bin/env bash
# Field sampler pilot (2026-12-04): choose field settings before the long field reruns.
# Rows: plates SP3 (problem plate) and SP8, T = 5 and 10 d, discrepancy creep_gp (largest parameter set).
# A: preconditioned HMC 32 x 1500 (500 burn, n_leap 8).  B: blocked 16 x 3000 (1000 burn).
# Rule: adopt the cheaper setting whose rows all reach R-hat <= 1.05 and ESS >= 200, provided A and B agree.
cd "$(dirname "$0")"; source .venv/bin/activate
while pgrep -f "runs/diag/hmc_32x1500_heldout" >/dev/null; do sleep 30; done
C="analyse --model runs/site_chittagong_st2d/model.pt --T 5 10 --model_err --discrepancy creep_gp --plates SP3,SP8 --threads 4"
caffeinate -i python -u field/chittagong.py $C --sampler hmc --n_leap 8 --chains 32 --iters 1500 --burn 500 --thin 5 --out runs/diag/field_pilot_hmc >> logs/field_pilot_hmc.log 2>&1 &
caffeinate -i python -u field/chittagong.py $C --sampler blocked --chains 16 --iters 3000 --burn 1000 --thin 10 --out runs/diag/field_pilot_blocked16 >> logs/field_pilot_blocked16.log 2>&1 &
wait
echo FIELD PILOT DONE
