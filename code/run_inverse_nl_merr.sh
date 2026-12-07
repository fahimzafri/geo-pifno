#!/usr/bin/env bash
# Nonlinear back-analysis WITH the surrogate model-error term (--model_err: RMS surrogate error on held-out test cases
# 100-199 added to the noise), 10 sites, same HMC settings as runs/inverse_nl (noise only, kept as the ablation).
# Waits for run_inverse_nl.sh to finish, then two GPU (MPS) workers share the sites through claim files; one final pass
# writes summary.json only if all 10 sites are done.
cd "$(dirname "$0")"; source .venv/bin/activate
while pgrep -f "run_inverse_nl.sh" >/dev/null; do sleep 60; done
OUT=runs/inverse_nl_merr
RUN="caffeinate -i nice -n 5 python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --model_err --out $OUT --no_summary --threads 2 --device mps"
W="^python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --model_err --out $OUT --no_summary"
n=$(pgrep -f "$W" | wc -l)
(( n < 1 )) && { $RUN --cases 0-9 >> logs/inverse_nl_merr.log 2>&1 & sleep 5; }
(( n < 2 )) && { $RUN --cases 5-9,4,3,2,1,0 >> logs/inverse_nl_merr_gpu2.log 2>&1 & }
sleep 10
while pgrep -f "$W" >/dev/null; do sleep 60; done
caffeinate -i python -u inverse_nl.py --data data/nl.npz --model runs/nl_mono2d/model.pt --model_err --out $OUT --cases 0-9 --threads 8 --device mps \
  >> logs/inverse_nl_merr.log 2>&1 && [[ -f $OUT/summary.json ]] && echo "NL MERR DONE" >> logs/inverse_nl_merr.log
