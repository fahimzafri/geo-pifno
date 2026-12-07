#!/usr/bin/env bash
# Step 5 runs after the linear 2-D chain and the nonlinear data: baselines, NL 2-D operators, OOD, super-resolution,
# back-analysis (3 showcase cases, 50-site calibration with/without surrogate-error term), NL back-analysis.
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate; mkdir -p runs logs
RUN="caffeinate -i python -u"
# 100-label controls: is the physics loss what helps when labels are scarce?
[[ -f runs/fno_100/model.pt ]]       || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 0   --n_label 100 --device mps --out runs/fno_100 > logs/fno_100.log 2>&1
[[ -f runs/pifno_100_l1/model.pt ]]  || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 1.0 --n_label 100 --device mps --out runs/pifno_100_l1 > logs/pifno_100_l1.log 2>&1
[[ -f runs/st2d_100_nophys/results.json ]] || $RUN train_st.py --data data/consol.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 \
      --epochs 100 --lam_phys 0 --n_label 100 --device mps --out runs/st2d_100_nophys > logs/st2d_100_nophys.log 2>&1
[[ -f runs/st2d_100_l1/results.json ]] || $RUN train_st.py --data data/consol.npz --backbone fno2d --width 32 --modes 12 16 8 --batch 16 \
      --epochs 100 --lam_phys 1.0 --n_label 100 --device mps --out runs/st2d_100_l1 > logs/st2d_100_l1.log 2>&1
[[ -f runs/deeponet_full/results.json ]] || $RUN baselines.py --arch deeponet --data data/consol.npz --epochs 100 --device mps --out runs/deeponet_full > logs/deeponet_full.log 2>&1
[[ -f runs/unet_full/results.json ]]     || $RUN baselines.py --arch unet     --data data/consol.npz --epochs 100 --device mps --out runs/unet_full > logs/unet_full.log 2>&1
[[ -f runs/nl_mono2d/results.json ]]   || $RUN train_nl.py --data data/nl.npz --mode monotone --backbone fno2d --width 32 --modes 12 16 8 --batch 16 --epochs 80 --device mps --out runs/nl_mono2d > logs/nl_mono2d.log 2>&1
[[ -f runs/nl_general2d/results.json ]] || $RUN train_nl.py --data data/nl.npz --mode general --backbone fno2d --width 32 --modes 12 16 8 --batch 16 --epochs 80 --device mps --out runs/nl_general2d > logs/nl_general2d.log 2>&1
$RUN eval_ood.py --runs runs/fno_full runs/pifno_full runs/fno_100 runs/pifno_100 runs/pifno_100_l1 runs/st2d_100 runs/st2d_100_nophys runs/st2d_100_l1 runs/deeponet_full runs/unet_full runs/st2d_full runs/st3d_full --out runs/ood > logs/ood.log 2>&1
[[ -f runs/superres/superres.json ]] || $RUN superres.py --model runs/st2d_full/model.pt --n 50 --out runs/superres > logs/superres.log 2>&1
for c in 0 1 2; do
  [[ -f runs/inverse_case$c/inverse_results.json ]] || $RUN inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --case $c --out runs/inverse_case$c > logs/inverse_case$c.log 2>&1
done
[[ -f runs/calib/calibration_summary.json ]]      || $RUN inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --out runs/calib > logs/calib.log 2>&1
[[ -f runs/calib_merr/calibration_summary.json ]] || $RUN inverse.py --data data/consol.npz --model runs/st2d_full/model.pt --cases 0-49 --model_err --out runs/calib_merr > logs/calib_merr.log 2>&1
[[ -f runs/inverse_nl/summary.json ]] || $RUN inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --cases 0-9 --model_err --out runs/inverse_nl > logs/inverse_nl.log 2>&1
echo STAGE5 DONE
