#!/usr/bin/env bash
# Full pipeline on an Apple-silicon Mac (tested design target: MacBook Air M4, 16 GB).
#   bash run_mac.sh            # everything, skipping steps whose outputs already exist
#   STEP=nl bash run_mac.sh    # only the nonlinear part (STEP = setup | linear | nl | all)
# Keep the laptop on power. `caffeinate` stops it sleeping during long runs.
# A fanless Air throttles under long load: expect epochs to slow by ~20-40% after the first minutes.
set -euo pipefail
cd "$(dirname "$0")"
STEP=${STEP:-all}
WORKERS=${WORKERS:-8}          # solver processes for data generation (M4: 4 performance + 6 efficiency cores)
DEVICE=${DEVICE:-auto}         # auto | mps | cpu   (check_mac.py tells you which is faster)
EP_LIN=${EP_LIN:-100}
EP_ST=${EP_ST:-60}
EP_NL=${EP_NL:-80}
RUN="caffeinate -i python -u"

if [[ $STEP == setup || $STEP == all ]]; then
  if [[ ! -d .venv ]]; then
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install torch numpy scipy matplotlib
  fi
fi
source .venv/bin/activate
mkdir -p data runs logs

if [[ $STEP == setup || $STEP == all ]]; then
  $RUN check_mac.py | tee logs/check_mac.txt
fi

# ---------------- linear problem: data, baselines, Duhamel operators, back-analysis ----------------
if [[ $STEP == linear || $STEP == all ]]; then
  [[ -f data/consol.npz ]] || $RUN make_dataset.py --n_train 2000 --n_test 200 --workers $WORKERS --out data/consol.npz
  # Baseline 2-D FNO, load history as channels (full and 100 labels)
  [[ -f runs/fno_full/model.pt   ]] || $RUN train.py --data data/consol.npz --epochs $EP_LIN --lam_phys 0   --device $DEVICE --out runs/fno_full   | tee logs/fno_full.log
  [[ -f runs/pifno_full/model.pt ]] || $RUN train.py --data data/consol.npz --epochs $EP_LIN --lam_phys 0.1 --device $DEVICE --out runs/pifno_full | tee logs/pifno_full.log
  [[ -f runs/pifno_100/model.pt  ]] || $RUN train.py --data data/consol.npz --epochs $EP_LIN --lam_phys 0.1 --n_label 100 --device $DEVICE --out runs/pifno_100 | tee logs/pifno_100.log
  # Duhamel space-time operator: cheap 2-D backbone and true 3-D FNO backbone
  [[ -f runs/st2d_full/model.pt ]] || $RUN train_st.py --data data/consol.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 \
        --epochs $EP_LIN --lam_phys 0.1 --device $DEVICE --compare runs/pifno_full/model.pt --out runs/st2d_full | tee logs/st2d_full.log
  [[ -f runs/st3d_full/model.pt ]] || $RUN train_st.py --data data/consol.npz --backbone fno3d --width 16 --modes 8 12 8 --batch 8 \
        --epochs $EP_ST --lam_phys 0.1 --device $DEVICE --compare runs/pifno_full/model.pt --out runs/st3d_full | tee logs/st3d_full.log
  [[ -f runs/st3d_100/model.pt  ]] || $RUN train_st.py --data data/consol.npz --backbone fno3d --width 16 --modes 8 12 8 --batch 8 \
        --epochs $EP_ST --lam_phys 0.1 --n_label 100 --device $DEVICE --compare runs/pifno_100/model.pt --out runs/st3d_100 | tee logs/st3d_100.log
  $RUN evaluate.py --data data/consol.npz --runs runs/fno_full runs/pifno_full runs/pifno_100 --out runs/eval
  for c in 0 1 2; do
    $RUN inverse.py --data data/consol.npz --model runs/st3d_full/model.pt --case $c --t_obs 120 --t_decide 180 --out runs/inverse_case$c
  done
fi

# ---------------- nonlinear large-strain problem ----------------
if [[ $STEP == nl || $STEP == all ]]; then
  [[ -f data/nl.npz ]] || $RUN make_nl_dataset.py --n_train 1000 --n_test 200 --workers $WORKERS --out data/nl.npz
  [[ -f runs/nl_mono3d/model.pt ]] || $RUN train_nl.py --data data/nl.npz --mode monotone --backbone fno3d --width 16 --modes 8 12 8 \
        --batch 8 --epochs $EP_NL --device $DEVICE --out runs/nl_mono3d | tee logs/nl_mono3d.log
  [[ -f runs/nl_mono2d/model.pt ]] || $RUN train_nl.py --data data/nl.npz --mode monotone --backbone fno2d --width 32 --modes 12 16 8 \
        --batch 16 --epochs $EP_NL --device $DEVICE --out runs/nl_mono2d | tee logs/nl_mono2d.log
  [[ -f runs/nl_general2d/model.pt ]] || $RUN train_nl.py --data data/nl.npz --mode general --backbone fno2d --width 32 --modes 12 16 8 \
        --batch 16 --epochs $EP_NL --device $DEVICE --out runs/nl_general2d | tee logs/nl_general2d.log
fi

echo "Done. Key results: runs/*/results.json, runs/eval/metrics.json, runs/inverse_case*/inverse_results.json"
