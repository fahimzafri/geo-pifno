"""Clean timings and break-even analysis. RUN ON AN IDLE MACHINE (no training in parallel).

python timing.py --out runs/timing
Per-evaluation cost of the reference solvers (one process, as used for data generation) and of each
trained surrogate (CPU batch 1, CPU batch 8 = one MCMC iteration with 8 chains, MPS batch 8).
Break-even number of forward evaluations N* = (data generation + training cost) / (t_solver - t_surrogate).
"""
import argparse, json, os, time
import numpy as np
import torch
from config import Config
from fields import KLField, sample_case
from solver import solve
from nl_solver import solve_nl


def best_of(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def surrogate_cost(name, run, d, nl=False):
    dev_list = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    ck = torch.load(f"{run}/model.pt", map_location="cpu")
    out = {}
    for dev in dev_list:
        if nl:
            from inverse_nl import load_nl
            from fno3d import SpaceTimeOperator
            cfg = Config()
            m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck["backbone"], n_extra=1)
            m.load_state_dict(ck["model"]); m.eval().to(dev); st = ck["stats"]
            f = lambda lk, dr, q, cc: m((lk - st["mu"]) / st["sd"], dr, q, ((cc - 1.0) / 0.4)[:, None])
        elif ck.get("arch") in ("deeponet", "unet"):
            from baselines import build, make_predict
            cfg = Config(); m = build(ck["arch"], cfg, ck.get("hp")); m.load_state_dict(ck["model"]); m.eval().to(dev)
            f = make_predict(ck["arch"], m, ck["stats"], cfg, dev)
        elif ck.get("arch", "fno2d") == "fno2d":
            from fno import FNO2d, build_inputs
            cfg = Config(); m = FNO2d(4 + cfg.nt, cfg.nt, width=ck["width"], modes=tuple(ck.get("modes2d", (12, 16)))); m.load_state_dict(ck["model"]); m.eval().to(dev)
            st = ck["stats"]; f = lambda lk, dr, q: m(build_inputs(lk, dr, q, st, cfg.q_scale), dr) * cfg.q_scale
        else:
            from fno3d import SpaceTimeOperator
            cfg = Config()
            m = SpaceTimeOperator(cfg.nt, ck["mode"], ck["width"], tuple(ck["modes"]), backbone=ck.get("backbone", "fno3d"), **ck.get("don", {}))
            m.load_state_dict(ck["model"]); m.eval().to(dev); st = ck["stats"]
            f = lambda lk, dr, q: m((lk - st["mu"]) / st["sd"], dr, q)
        for B in (1, 8):
            args = [torch.tensor(d["log_k_eff"][:B], dtype=torch.float32).to(dev), torch.tensor(d["drain"][:B]).to(dev),
                    torch.tensor(d["q"][:B], dtype=torch.float32).to(dev)]
            if nl:
                args.append(torch.tensor(d["Cc"][:B], dtype=torch.float32).to(dev))

            def call():
                with torch.no_grad():
                    f(*args)
                if dev == "mps":
                    torch.mps.synchronize()
            call()
            out[f"{dev}_b{B}_ms_per_case"] = 1e3 * best_of(call) / B
    print(name, {k: round(v, 2) for k, v in out.items()}, flush=True)
    return out


def train_seconds(run):
    for fn in ("results.json", "history.json"):
        p = f"{run}/{fn}"
        if os.path.exists(p):
            j = json.load(open(p))
            if "train_seconds" in j:
                return j["train_seconds"]
            return float(sum(h["sec"] for h in j["history"]))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/timing")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cfg = Config(); kl = KLField(cfg); rng = np.random.default_rng(999)
    cases = [sample_case(cfg, kl, rng) for _ in range(30)]
    t_lin = float(np.median([best_of(lambda c=c: solve(cfg, c), 1) for c in cases]))
    t_nl = []
    for c in cases[:6]:
        c = dict(c); c["Cc"] = rng.uniform(0.6, 1.4)
        t = time.perf_counter(); solve_nl(cfg, c); t_nl.append(time.perf_counter() - t)
    t_nl = float(np.median(t_nl))
    print(f"solver: linear {1e3*t_lin:.1f} ms, nonlinear {1e3*t_nl:.0f} ms", flush=True)
    dl = np.load("data/consol.npz"); dlin = {k: dl[f"test_{k}"][:8] for k in ("log_k_eff", "drain", "q")}
    res = dict(solver_linear_ms=1e3 * t_lin, solver_nl_ms=1e3 * t_nl, models={})
    n_lin = dl["train_u"].shape[0] + dl["test_u"].shape[0]
    lin = [("pifno_full", False, 1), ("st2d_full", False, 2), ("st3d_full", False, 2), ("deeponet_full", False, 1), ("unet_full", False, 1)]
    nlr = [("nl_mono2d", True, 1), ("nl_mono3d", True, 1), ("nl_general2d", True, 1)]
    dn = None
    if os.path.exists("data/nl.npz"):
        z = np.load("data/nl.npz"); dn = {k: z[f"test_{k}"][:8] for k in ("log_k_eff", "drain", "q", "Cc")}
        n_nl = z["train_u"].shape[0] + z["test_u"].shape[0]
    for name, nl, solves_per_case in lin + nlr:
        run = f"{a.runs}/{name}"
        if not os.path.exists(f"{run}/model.pt") or (nl and dn is None):
            continue
        c = surrogate_cost(name, run, dn if nl else dlin, nl)
        t_solver = t_nl if nl else t_lin
        data_s = (n_nl if nl else n_lin) * solves_per_case * t_solver   # Duhamel also needs unit-step labels
        tr_s = train_seconds(run)
        best = min(v for k, v in c.items() if k.endswith("b8_ms_per_case")) / 1e3
        gain = t_solver - best
        c.update(train_seconds=tr_s, data_cpu_seconds=data_s, best_b8_ms_per_case=1e3 * best,
                 speedup_b8=t_solver / best,
                 breakeven_evals=(data_s + (tr_s or 0)) / gain if gain > 0 else None,
                 breakeven_mcmc_runs_12000=((data_s + (tr_s or 0)) / gain / 12000) if gain > 0 else None)
        res["models"][name] = c
    json.dump(res, open(f"{a.out}/timing.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
