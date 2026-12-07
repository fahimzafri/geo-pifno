#!/usr/bin/env bash
# Switch the targeted calibration to preconditioned HMC if the held-out pilot confirms (decided 2026-12-04).
# Rule fixed before seeing sites 62/63: every held-out pilot site (60-63) has max R-hat <= 1.05 and min ESS >= 200.
# Confirmed -> the blocked queue (run_calib_blocked.sh) is stopped after the solver-reference run, and the targeted
# design runs with HMC (32 chains x 1500 it, 500 burn, n_leap 8; sites with R-hat > 1.05 rerun at 3000 it / 1000 burn).
# Not confirmed -> nothing changes. Resumable: rerunning this script skips finished work.
cd "$(dirname "$0")"; source .venv/bin/activate
RUN="caffeinate -i python -u"
P=runs/diag/hmc_32x1500_heldout
while pgrep -f "$P" >/dev/null; do sleep 60; done
python - <<'PY' > logs/hmc_switch_decision.txt; OK=$?
import json, sys
bad = []
for ck in (60, 61, 62, 63):
    try:
        m = json.load(open(f"runs/diag/hmc_32x1500_heldout/site_0{ck}.json"))["mcmc"]
    except FileNotFoundError:
        bad.append(f"site {ck}: missing"); continue
    print(f"site {ck}: R-hat {m['rhat_max']:.3f}, ESS {m['ess_min']:.0f}")
    if not (m["rhat_max"] <= 1.05 and m["ess_min"] >= 200):
        bad.append(f"site {ck} fails")
print("DECISION:", "switch targeted calibration to HMC" if not bad else "keep blocked sampler (" + "; ".join(bad) + ")")
sys.exit(1 if bad else 0)
PY
cat logs/hmc_switch_decision.txt
[[ $OK -eq 0 ]] || { echo "pilot did not confirm; blocked queue continues"; exit 0; }
touch logs/.calib_switched_hmc
pkill -f run_calib_blocked.sh                      # stops the queue only; a running solver-reference job keeps going
pkill -f "sampler blocked.*out runs/calib_targeted"  # in case the old queue already started the targeted run (it resumes as HMC)
while pgrep -f "out runs/calib_solver_ref" >/dev/null; do sleep 60; done
S="--data data/consol.npz --sampler blocked --chains 32 --iters 6000 --burn 2000 --thin 10 --rerun_rhat 1.05 --rerun_iters 12000 --rerun_burn 4000"
[[ -f runs/calib_solver_ref/calibration_summary.json ]] || $RUN inverse.py $S --model solver --procs 8 --cases 3,11,12 --design targeted --design_cases 0-49 --out runs/calib_solver_ref >> logs/calib_solver_ref.log 2>&1
H="--data data/consol.npz --sampler hmc --n_leap 8 --chains 32 --iters 1500 --burn 500 --thin 5 --rerun_rhat 1.05 --rerun_iters 3000 --rerun_burn 1000"
[[ -f runs/calib_targeted/calibration_summary.json ]] || $RUN inverse.py $H --model runs/st2d_full/model.pt --device mps --cases 0-49 --design targeted --design_cases 0-49 --out runs/calib_targeted >> logs/calib_targeted.log 2>&1
echo CALIB DONE >> logs/run_calib_blocked.out
echo CALIB DONE
