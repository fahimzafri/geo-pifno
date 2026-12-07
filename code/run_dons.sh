#!/usr/bin/env bash
# Stabilised retrain (outside the equal-budget protocol, disclosed as such): best search config of each DeepONet family,
# lr 5e-4, cosine schedule, grad-norm clip 1.0, 100 epochs on all 2000 training cases. Plus a lambda = 0 Duhamel-DeepONet
# to separate the Duhamel structure from the physics loss.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i python -u"
until [[ -f runs/tuned/deeponet/results.json ]]; do sleep 60; done
STAB="--lr 5e-4 --sched cosine --clip 1.0 --epochs 100 --batch 16 --device mps --p 64 --tw 256"
[[ -f runs/stab/deeponet/results.json ]] || $RUN baselines.py --arch deeponet $STAB --out runs/stab/deeponet > logs/stab_deeponet.log 2>&1
[[ -f runs/stab/duhamel_deeponet/results.json ]] || $RUN train_st.py --backbone deeponet --lam_phys 0.1 $STAB --out runs/stab/duhamel_deeponet > logs/stab_duhamel_deeponet.log 2>&1
[[ -f runs/stab/duhamel_deeponet_nophys/results.json ]] || $RUN train_st.py --backbone deeponet --lam_phys 0 $STAB --out runs/stab/duhamel_deeponet_nophys > logs/stab_duhamel_deeponet_nophys.log 2>&1
$RUN eval_ood.py --runs runs/deeponet_full runs/stab/deeponet runs/stab/duhamel_deeponet runs/stab/duhamel_deeponet_nophys --out runs/ood > logs/ood_stab.log 2>&1
echo DONS DONE
