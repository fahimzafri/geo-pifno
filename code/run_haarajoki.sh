#!/usr/bin/env bash
# Haarajoki field case (assumptions: field_data/haarajoki/ASSUMPTIONS.md): site operators, then the blind forecast for both sections,
# all five discrepancy options, blocked sampler with the Chittagong settings (16 chains x 3000 it, 1000 burn, thin 10).
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i nice -n 10 python -u"
for S in pvd nodrain; do
  [[ -f data/site_haarajoki_$S.npz ]] || $RUN field/haarajoki.py data --section $S --workers 6 --out data/site_haarajoki_$S.npz > logs/site_haarajoki_${S}_data.log 2>&1
  [[ -f runs/site_haarajoki_${S}_st2d/results.json ]] || $RUN train_st.py --data data/site_haarajoki_$S.npz --backbone fno2d --width 32 \
      --modes 12 16 8 --batch 16 --epochs 100 --lam_phys 0.1 --device mps --out runs/site_haarajoki_${S}_st2d > logs/site_haarajoki_${S}_st2d.log 2>&1
done
[[ "$1" == "train_only" ]] && { echo TRAIN DONE; exit 0; }
for S in pvd nodrain; do
  for V in none white gp creep creep_gp; do
    O=runs/field_haarajoki_${S}_$V
    [[ -f $O/field_summary.json ]] || $RUN field/haarajoki.py analyse --section $S --model runs/site_haarajoki_${S}_st2d/model.pt \
        --data data/site_haarajoki_$S.npz --model_err --discrepancy $V --threads 1 --out $O > logs/field_haarajoki_${S}_$V.log 2>&1 &
  done
done
wait
echo HAARAJOKI DONE
