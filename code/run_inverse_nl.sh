#!/usr/bin/env bash
# Nonlinear back-analysis, 10 synthetic sites: preconditioned HMC (32 chains x 1500 it, rerun at 3000 if R-hat > 1.05 or
# ESS < 200), noise-only likelihood. Two GPU (MPS) workers share the sites through claim files
# (runs/inverse_nl/ckpt/site_XXX.claim); a site whose worker died is taken over from its checkpoint.
# When no worker is left, one pass over all 10 sites (loaded from disk) writes summary.json (only if all 10 are done).
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i nice -n 5 python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --out runs/inverse_nl --no_summary --threads 2 --device mps"
W="^python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --out runs/inverse_nl --no_summary"
n=$(pgrep -f "$W" | wc -l)
(( n < 1 )) && { $RUN --cases 5-9,4,3,2,1,0 >> logs/inverse_nl_gpu.log 2>&1 & sleep 5; }
(( n < 2 )) && { $RUN --cases 0-9 >> logs/inverse_nl_gpu2.log 2>&1 & }
sleep 10
while pgrep -f "$W" >/dev/null; do sleep 60; done
caffeinate -i python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --out runs/inverse_nl --cases 0-9 --threads 8 --device mps \
  >> logs/inverse_nl.log 2>&1 && [[ -f runs/inverse_nl/summary.json ]] && echo "NL DONE" >> logs/inverse_nl.log
