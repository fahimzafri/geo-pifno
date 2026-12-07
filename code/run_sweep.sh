#!/usr/bin/env bash
# Training-set-size sweep, PI-FNO vs Duhamel (2-D backbone), MPS.
# Epochs scaled so small sets still get >= ~6000 optimiser steps: epochs = max(100, 100*1000/n).
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate; mkdir -p runs/sweep logs/sweep
RUN="caffeinate -i python -u"
for n in 100 250 500 1000 2000; do
  ep=$(( 100000 / n )); (( ep < 100 )) && ep=100
  [[ -f runs/sweep/pifno_n$n/staged.json ]] || { $RUN train.py --data data/consol.npz --n_train $n --epochs $ep --lam_phys 0.1 --device mps --out runs/sweep/pifno_n$n > logs/sweep/pifno_n$n.log 2>&1; $RUN staged_eval.py runs/sweep/pifno_n$n; }
  [[ -f runs/sweep/st2d_n$n/results.json ]] || $RUN train_st.py --data data/consol.npz --n_train $n --backbone fno2d --width 32 --modes 12 16 8 --batch 16 --epochs $ep --lam_phys 0.1 --device mps --out runs/sweep/st2d_n$n > logs/sweep/st2d_n$n.log 2>&1
done
echo SWEEP DONE
