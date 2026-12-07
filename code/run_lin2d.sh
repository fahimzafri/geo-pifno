#!/usr/bin/env bash
# Linear study, 2-D backbones only (MPS). Same run-folder names as run_mac.sh.
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate; mkdir -p data runs logs
RUN="caffeinate -i python -u"; D=mps
[[ -f data/consol.npz ]] || $RUN make_dataset.py --n_train 2000 --n_test 200 --workers 8 --out data/consol.npz
[[ -f runs/fno_full/model.pt   ]] || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 0   --device $D --out runs/fno_full   > logs/fno_full.log 2>&1
[[ -f runs/pifno_full/model.pt ]] || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 0.1 --device $D --out runs/pifno_full > logs/pifno_full.log 2>&1
[[ -f runs/pifno_100/model.pt  ]] || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 0.1 --n_label 100 --device $D --out runs/pifno_100 > logs/pifno_100.log 2>&1
[[ -f runs/st2d_full/results.json ]] || $RUN train_st.py --data data/consol.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 \
      --epochs 100 --lam_phys 0.1 --device $D --compare runs/pifno_full/model.pt --out runs/st2d_full > logs/st2d_full.log 2>&1
[[ -f runs/st2d_100/results.json ]] || $RUN train_st.py --data data/consol.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 \
      --epochs 100 --lam_phys 0.1 --n_label 100 --device $D --compare runs/pifno_100/model.pt --out runs/st2d_100 > logs/st2d_100.log 2>&1
$RUN evaluate.py --data data/consol.npz --runs runs/fno_full runs/pifno_full runs/pifno_100 --out runs/eval > logs/eval.log 2>&1
echo LIN2D DONE
