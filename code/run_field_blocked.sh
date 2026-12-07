#!/usr/bin/env bash
# Field reruns with the blocked likelihood-informed sampler, 16 chains x 3000 it (chosen by the field pilot 2026-12-04:
# all pilot rows R-hat <= 1.02, ESS >= 765 at ~17 min/row; HMC crashed on a non-PD GP covariance), started only after the
# calibration queue finishes. Old pcn 8x1500 results are kept under runs/_superseded_field_*.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i nice -n 10 python -u"
# 2026-12-04: no longer waits for the calibration (CPU and GPU used together): the calibration saturates the GPU,
# these runs use the idle CPU cores at low priority (nice 10) so they do not slow the calibration driver.
for V in none white gp creep creep_gp; do
  if [[ -d runs/field_$V && ! -f runs/field_$V/.blocked ]]; then
    mv runs/field_$V runs/_superseded_field_${V}_pcn8x1500; [[ -f logs/field_$V.log ]] && mv logs/field_$V.log logs/_superseded_field_${V}_pcn8x1500.log
  fi
done
for V in none white gp creep creep_gp; do
  [[ -f runs/field_$V/field_summary.json ]] || { mkdir -p runs/field_$V; touch runs/field_$V/.blocked
    $RUN field/chittagong.py analyse --model runs/site_chittagong_st2d/model.pt --T 5 10 20 --model_err --discrepancy $V \
      --sampler blocked --chains 16 --iters 3000 --burn 1000 --thin 10 --threads 1 --out runs/field_$V >> logs/field_$V.log 2>&1 & }
done
wait
echo FIELD DONE
