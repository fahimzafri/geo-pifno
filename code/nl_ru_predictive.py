"""Nonlinear back-analysis: add the surrogate's own r_u error to the posterior predictive of r_u.

The model-error likelihood (inverse_nl.py --model_err) widens the data misfit, but the predicted r_u at the decision date
still comes from the surrogate alone, so its bands omit the surrogate error. Here the error of r_u at the decision date is
measured on the held-out cases used for the model error (--err_cases, default 100-199): delta = r_u(solver) - r_u(surrogate
at the true inputs). Each posterior draw then gets an independent delta resampled from that set:
r_u,pred = r_u,surrogate(draw) + delta. This corrects the mean bias and adds the spread. Posterior draws are rebuilt from
the saved chains (site_XXX_chains.npz); a check compares them with the stored percentiles.

python nl_ru_predictive.py runs/inverse_nl_merr   ->  runs/inverse_nl_merr/ru_predictive.json
"""
import argparse, glob, json
import numpy as np
import torch
from config import Config
from fields import KLField
from inverse import sensors, RU_THRESHOLDS
from inverse_nl import load_nl, site, cc_of, parse_range


def ru_of(predict, cfg, lk, drain_t, q, Cc, itd, pr, pc):
    out = []
    with torch.no_grad():
        for i in range(0, len(lk), 100):
            u = predict(lk[i:i + 100], drain_t.expand(len(lk[i:i + 100]), -1, -1), torch.tensor(q)[None].expand(len(lk[i:i + 100]), -1),
                        Cc[i:i + 100]).cpu()
            out.append((u[:, itd][:, pr, pc].mean(1) / max(float(q[itd]), 1e-6)).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--data", default="data/nl.npz"); ap.add_argument("--model", default="runs/nl_mono2d/model.pt")
    ap.add_argument("--err_cases", default="100-199"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    cfg = Config(); kl = KLField(cfg); d = np.load(a.data); predict = load_nl(a.model)
    files = sorted(glob.glob(f"{a.run}/site_[0-9][0-9][0-9].json"))
    t_dec = {json.load(open(f))["t_decide"] for f in files}
    assert len(t_dec) == 1, t_dec
    itd = int(np.argmin(np.abs(cfg.times - t_dec.pop())))

    # surrogate r_u error at the decision date on held-out cases, at the true inputs
    delta, ru_sol = [], []
    for ck in parse_range(a.err_cases):
        c = site(cfg, kl, d, ck); _, _, pr, pc = sensors(cfg, c["drain"])
        rs = ru_of(predict, cfg, torch.tensor(c["log_k_eff"])[None], torch.tensor(c["drain"]), c["q"],
                   torch.tensor([c["Cc"]], dtype=torch.float32), itd, pr, pc)[0]
        rt = float(c["u"][itd][pr, pc].mean() / max(float(c["q"][itd]), 1e-6))
        delta.append(rt - rs); ru_sol.append(rt)
    delta = np.array(delta)
    err = dict(n_cases=len(delta), bias_solver_minus_surrogate=float(delta.mean()), sd=float(delta.std(ddof=1)),
               rmse=float(np.sqrt((delta ** 2).mean())), pct_5_50_95=[float(v) for v in np.percentile(delta, [5, 50, 95])])
    print("held-out r_u error (solver - surrogate):", json.dumps(err), flush=True)

    rng = np.random.default_rng(a.seed); sites = {}
    phi = torch.tensor(kl.phi * np.sqrt(kl.lam), dtype=torch.float32)
    for f in files:
        r = json.load(open(f)); ck = r["case"]; c = site(cfg, kl, d, ck); _, _, pr, pc = sensors(cfg, c["drain"])
        z = torch.tensor(np.load(f.replace(".json", "_chains.npz"))["z"]).reshape(-1, cfg.n_kl + 1).float()
        lk = (cfg.log_k_mean + cfg.log_k_std * (z[:, :cfg.n_kl] @ phi.T).reshape(len(z), cfg.nz, cfg.nx)
              + float(np.log(c["sr"])) * torch.tensor(c["smear"], dtype=torch.float32))
        ru = ru_of(predict, cfg, lk, torch.tensor(c["drain"]), c["q"], cc_of(z[:, cfg.n_kl]), itd, pr, pc)
        check = float(np.max(np.abs(np.percentile(ru, [5, 25, 50, 75, 95]) - np.array(r["ru_post_pct"]))))
        pred = ru + rng.choice(delta, size=len(ru), replace=True)
        pp = [float(v) for v in np.percentile(pred, [5, 25, 50, 75, 95])]; rt = r["ru_true"]
        sites[ck] = dict(ru_true=rt, ru_post_pct=r["ru_post_pct"], ru_pred_pct=pp, rebuild_check_maxabs=check,
                         in90_post=bool(r["ru_post_pct"][0] <= rt <= r["ru_post_pct"][4]), in90_pred=bool(pp[0] <= rt <= pp[4]),
                         in50_pred=bool(pp[1] <= rt <= pp[3]),
                         P_safe_post={str(t): r["P_safe_post_by_thr"][str(t)] for t in RU_THRESHOLDS},
                         P_safe_pred={str(t): float((pred < t).mean()) for t in RU_THRESHOLDS},
                         truly_safe={str(t): bool(rt < t) for t in RU_THRESHOLDS})
        s = sites[ck]
        print(f"site {ck}: true {rt:.3f} | post 90% {s['ru_post_pct'][0]:.3f}-{s['ru_post_pct'][4]:.3f} ({'in' if s['in90_post'] else 'OUT'}) | "
              f"pred 90% {pp[0]:.3f}-{pp[4]:.3f} ({'in' if s['in90_pred'] else 'OUT'}) | rebuild check {check:.4f}", flush=True)

    def calls(key):
        fs = fu = n_unsafe = 0
        for s in sites.values():
            for t in RU_THRESHOLDS:
                safe_call = s[key][str(t)] > 0.95; truly = s["truly_safe"][str(t)]
                fs += safe_call and not truly; fu += (not safe_call) and truly; n_unsafe += not truly
        return dict(false_safe=fs, false_unsafe=fu, n_truly_unsafe_site_thresholds=n_unsafe)
    summ = dict(run=a.run, t_decide_index=itd, err=err, n_sites=len(sites),
                cover90_ru_post=sum(s["in90_post"] for s in sites.values()), cover90_ru_pred=sum(s["in90_pred"] for s in sites.values()),
                cover50_ru_pred=sum(s["in50_pred"] for s in sites.values()),
                mean_width90_post=float(np.mean([s["ru_post_pct"][4] - s["ru_post_pct"][0] for s in sites.values()])),
                mean_width90_pred=float(np.mean([s["ru_pred_pct"][4] - s["ru_pred_pct"][0] for s in sites.values()])),
                calls_post=calls("P_safe_post"), calls_pred=calls("P_safe_pred"), thresholds=list(RU_THRESHOLDS),
                max_rebuild_check=float(max(s["rebuild_check_maxabs"] for s in sites.values())), sites=sites)
    json.dump(summ, open(f"{a.run}/ru_predictive.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "sites"}, indent=1))


if __name__ == "__main__":
    main()
