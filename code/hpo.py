"""Equal-budget hyperparameter search for every operator family (fair comparison).

python hpo.py --family deeponet            # or: pifno, duhamel_fno, unet, duhamel_deeponet
python hpo.py --make_val                   # once: data/consol_val.npz = train[:1800] / validation = train[1800:2000]

Budget per family (identical): N_TRIALS configurations x SEARCH_EPOCHS epochs on 1800 training cases, selected by
the staged-load relative L2 error on 200 held-out VALIDATION cases (never the test set). Trial 0 is always the
family's default configuration. The selected configuration is then retrained for FINAL_EPOCHS on all 2000 training
cases and scored once on the 200 test cases (runs/tuned/<family>). Wall-clock time of every trial is recorded.
"""
import argparse, itertools, json, os, subprocess, sys, time
import numpy as np

N_TRIALS, SEARCH_EPOCHS, FINAL_EPOCHS, SEED = 8, 30, 100, 0
PY = sys.executable

FAMILIES = {
    # script, fixed args, default config, search grid
    "pifno": ("train.py", ["--lam_phys", "0.1", "--batch", "16"],
              dict(lr=2e-3, width=32, modes="12 16"),
              dict(lr=[1e-3, 2e-3, 3e-3, 5e-3], width=[24, 32, 48], modes=["8 12", "12 16", "16 20"])),
    "duhamel_fno": ("train_st.py", ["--backbone", "fno2d", "--lam_phys", "0.1", "--batch", "16"],
                    dict(lr=3e-3, width=32, modes="12 16 8"),
                    dict(lr=[1e-3, 2e-3, 3e-3, 5e-3], width=[24, 32, 48], modes=["8 12 8", "12 16 8", "16 20 8"])),
    "unet": ("baselines.py", ["--arch", "unet", "--batch", "16"],
             dict(lr=1e-3, width=32, wd=1e-4),
             dict(lr=[3e-4, 1e-3, 2e-3, 3e-3], width=[16, 32, 48], wd=[1e-5, 1e-4, 1e-3])),
    "deeponet": ("baselines.py", ["--arch", "deeponet", "--batch", "16"],
                 dict(lr=1e-3, p=128, tw=64),
                 dict(lr=[3e-4, 1e-3, 2e-3, 3e-3], p=[64, 128, 256], tw=[64, 128, 256])),
    "duhamel_deeponet": ("train_st.py", ["--backbone", "deeponet", "--lam_phys", "0.1", "--batch", "16"],
                         dict(lr=1e-3, p=128, tw=128),
                         dict(lr=[3e-4, 1e-3, 2e-3, 3e-3], p=[64, 128, 256], tw=[64, 128, 256])),
}


def configs(family):
    _, _, default, grid = FAMILIES[family]
    keys = list(grid); allc = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    allc = [c for c in allc if c != default]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(allc), N_TRIALS - 1, replace=False)
    return [default] + [allc[i] for i in pick]


def cli(c):
    out = []
    for k, v in c.items():
        out += [f"--{k}"] + str(v).split()
    return out


def score(family, run):
    if family == "pifno":
        return json.load(open(f"{run}/history.json"))["history"][-1]["test_rel_l2"], \
               float(sum(h["sec"] for h in json.load(open(f"{run}/history.json"))["history"]))
    j = json.load(open(f"{run}/results.json"))
    st = j["staged_test"]; m = st.get("spacetime") or st[next(k for k in st if isinstance(st[k], dict))]
    sec = j.get("train_seconds") or float(sum(h["sec"] for h in j["history"]))
    return m["rel_l2_mean"], sec


def run(script, args, out, log):
    if os.path.exists(f"{out}/model.pt"):
        return
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as fh:
        subprocess.run(["caffeinate", "-i", PY, "-u", script] + args + ["--out", out], stdout=fh, stderr=subprocess.STDOUT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILIES))
    ap.add_argument("--make_val", action="store_true")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    if a.make_val:
        d = np.load("data/consol.npz"); out = {}
        for k in d.files:
            if k.startswith("train_") and d[k].ndim > 0:
                out[k] = d[k][:1800]; out["test_" + k[6:]] = d[k][1800:2000]
            elif k.endswith("solve_time_per_case"):
                out[k] = d[k]
        np.savez_compressed("data/consol_val.npz", **out); print("wrote data/consol_val.npz"); return
    script, fixed, _, _ = FAMILIES[a.family]
    base = f"runs/hpo/{a.family}"; os.makedirs(base, exist_ok=True)
    trials = []
    for i, c in enumerate(configs(a.family)):
        out = f"{base}/trial_{i}"
        t0 = time.time()
        run(script, ["--data", "data/consol_val.npz", "--epochs", str(SEARCH_EPOCHS), "--device", a.device] + fixed + cli(c),
            out, f"logs/hpo/{a.family}_trial_{i}.log")
        v, sec = score(a.family, out)
        trials.append(dict(trial=i, config=c, val_rel_l2=v, train_seconds=sec))
        print(f"{a.family} trial {i} {c}: val rel L2 {v:.4f} ({sec:.0f}s)", flush=True)
        json.dump(dict(trials=trials), open(f"{base}/summary.json", "w"), indent=1)
    best = min(trials, key=lambda t: t["val_rel_l2"])
    final = f"runs/tuned/{a.family}"
    run(script, ["--data", "data/consol.npz", "--epochs", str(FINAL_EPOCHS), "--device", a.device] + fixed + cli(best["config"]),
        final, f"logs/tuned_{a.family}.log")
    test, sec = score(a.family, final)
    summ = dict(family=a.family, n_trials=N_TRIALS, search_epochs=SEARCH_EPOCHS, final_epochs=FINAL_EPOCHS,
                search_train_cases=1800, val_cases=200, trials=trials, best=best,
                search_seconds=float(sum(t["train_seconds"] for t in trials)), final_seconds=sec, test_rel_l2_final=test)
    json.dump(summ, open(f"{base}/summary.json", "w"), indent=1); print(json.dumps(summ["best"]), "test", test)


if __name__ == "__main__":
    main()
