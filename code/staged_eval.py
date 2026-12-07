"""Write <run>/staged.json: staged-load test metrics (same as train_st.staged_metrics) for any linear model.
python staged_eval.py runs/sweep/pifno_n100 [more runs...]"""
import json, sys
import torch
from config import Config
from train import load
from train_st import staged_metrics
from eval_ood import loader

if __name__ == "__main__":
    data = "data/consol.npz"; te = load(data, "test")
    for run in sys.argv[1:]:
        with torch.no_grad():
            m = staged_metrics(Config(), loader(run), te)
        json.dump(m, open(f"{run}/staged.json", "w"), indent=1); print(run, m["rel_l2_mean"])
