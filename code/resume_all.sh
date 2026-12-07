#!/usr/bin/env bash
# One command to pick up everything after a power cut, crash or hang:  bash code/resume_all.sh
# Safe to run any time: it starts only what is not already running. Finished sites/rows are skipped; the site or
# plate that was in progress resumes from its last checkpoint (saved every 60 s under runs/*/ckpt/).
cd "$(dirname "$0")"; source .venv/bin/activate
if [[ -f logs/.calib_switched_hmc ]]; then   # targeted calibration was switched to HMC (2026-12-04)
  pgrep -f "run_calib_targeted.sh" >/dev/null || { nohup ./run_calib_targeted.sh >> logs/run_calib_targeted.out 2>&1 & echo "started targeted (HMC) calibration queue"; }
else
  pgrep -f "run_calib_blocked.sh" >/dev/null || { nohup ./run_calib_blocked.sh >> logs/run_calib_blocked.out 2>&1 & echo "started calibration queue"; }
  pgrep -f "run_calib_targeted.sh" >/dev/null || { nohup ./run_calib_targeted.sh >> logs/run_calib_targeted.out 2>&1 & echo "started HMC switch watcher"; }
fi
pgrep -f "run_field_blocked.sh" >/dev/null || { nohup ./run_field_blocked.sh >> logs/run_field_blocked.out 2>&1 & echo "started field queue (waits for calibration)"; }
pgrep -f "run_redo.sh" >/dev/null || { nohup bash ./run_redo.sh >> logs/run_redo.out 2>&1 & echo "started final redo queue (waits for first passes)"; }
ls runs/field_haarajoki_{pvd,nodrain}_{none,white,gp,creep,creep_gp}/field_summary.json >/dev/null 2>&1 || pgrep -f "run_haarajoki.sh" >/dev/null || { nohup bash ./run_haarajoki.sh >> logs/run_haarajoki.out 2>&1 & echo "started Haarajoki forecasts"; }
grep -q "HAARAJOKI REDO DONE" logs/redo.out 2>/dev/null || ! grep -q "HAARAJOKI DONE" logs/run_haarajoki.out 2>/dev/null || pgrep -f "run_haarajoki_redo.sh" >/dev/null || { nohup bash ./run_haarajoki_redo.sh >> logs/run_haarajoki_redo.out 2>&1 & echo "started Haarajoki redo"; }
pgrep -f "run_field_redo2.sh" >/dev/null || { nohup bash ./run_field_redo2.sh >> logs/run_field_redo2.out 2>&1 & echo "started field redo2"; }
pgrep -f "caffeinate -dimsu" >/dev/null || { nohup caffeinate -dimsu -t 259200 >/dev/null 2>&1 & echo "keeping the Mac awake for 3 days"; }
[[ -f runs/sweep/st2d_n2000/results.json ]] || pgrep -f "run_sweep.sh" >/dev/null || { nohup bash ./run_sweep.sh >> logs/run_sweep.out 2>&1 & echo "started size sweep"; }
[[ -f runs/inverse_nl/summary.json ]] || pgrep -f "run_inverse_nl.sh" >/dev/null || { nohup bash ./run_inverse_nl.sh >/dev/null 2>&1 & echo "started NL back-analysis"; }
[[ -f runs/inverse_nl_merr/summary.json ]] || pgrep -f "run_inverse_nl_merr.sh" >/dev/null || { nohup bash ./run_inverse_nl_merr.sh >/dev/null 2>&1 & echo "queued NL back-analysis with model error"; }
sleep 2; pgrep -fl "inverse.py|chittagong.py|haarajoki.py" | cut -c1-160
