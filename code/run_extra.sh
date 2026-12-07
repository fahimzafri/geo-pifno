#!/usr/bin/env bash
# Physics-weight study + equal-budget hyperparameter search (runs alongside run_stage5.sh on MPS).
set -euo pipefail
cd "$(dirname "$0")"; source .venv/bin/activate; mkdir -p runs logs
RUN="caffeinate -i python -u"; ST="--backbone fno2d --width 32 --modes 12 16 8 --batch 16 --epochs 100 --device mps"
# (3) physics weight: lambda = 3, 10 at 100 labels; lambda = 1 at full labels
for L in 3 10; do
  [[ -f runs/pifno_100_l$L/model.pt ]]  || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys $L --n_label 100 --device mps --out runs/pifno_100_l$L > logs/pifno_100_l$L.log 2>&1
  [[ -f runs/st2d_100_l$L/results.json ]] || $RUN train_st.py --data data/consol.npz $ST --lam_phys $L --n_label 100 --out runs/st2d_100_l$L > logs/st2d_100_l$L.log 2>&1
done
[[ -f runs/pifno_full_l1/model.pt ]]   || $RUN train.py --data data/consol.npz --epochs 100 --lam_phys 1 --device mps --out runs/pifno_full_l1 > logs/pifno_full_l1.log 2>&1
[[ -f runs/st2d_full_l1/results.json ]] || $RUN train_st.py --data data/consol.npz $ST --lam_phys 1 --out runs/st2d_full_l1 > logs/st2d_full_l1.log 2>&1
# (1)+(2) equal-budget search: 8 trials x 30 epochs per family, selected on validation, best retrained 100 epochs
[[ -f data/consol_val.npz ]] || $RUN hpo.py --make_val
for F in duhamel_deeponet deeponet unet pifno duhamel_fno; do
  python -c "import json,sys; j=json.load(open('runs/hpo/$F/summary.json')); sys.exit(0 if 'test_rel_l2_final' in j else 1)" 2>/dev/null \
    || $RUN hpo.py --family $F > logs/hpo_$F.out 2>&1
done
# consistent staged-load metrics (in-distribution + OOD) for every new model
$RUN eval_ood.py --runs runs/pifno_100_l3 runs/pifno_100_l10 runs/st2d_100_l3 runs/st2d_100_l10 runs/pifno_full_l1 runs/st2d_full_l1 \
     runs/tuned/duhamel_deeponet runs/tuned/deeponet runs/tuned/unet runs/tuned/pifno runs/tuned/duhamel_fno --out runs/ood > logs/ood_extra.log 2>&1
echo EXTRA DONE
