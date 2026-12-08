"""Bayesian failure-risk analysis of the AI4I 2020 milling process, with "what if" scenarios.

Two models, both fitted in PyMC with priors taken from engineering knowledge:
  1. Tool life: Weibull survival model on the 120 tool lives in the data (46 failures, 74 planned
     replacements, which are right-censored).
  2. Process failures: soft physical limits for overstrain (wear x torque), power and heat dissipation,
     fitted on 80% of the operations; the other 20% are held out to check predictions.

Run:  python analysis.py   (first run samples both models, ~5 min; later runs reuse results/posterior.npz)
Out:  results/summary.json (key numbers), results/web.json (draws for the interactive page), results/*.png
"""
import json
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

ROOT = Path(__file__).parent
OUT = ROOT / "results"
SEED = 2026
TYPES = ["L", "M", "H"]  # product quality variants: low, medium, high

# --- Engineering knowledge, written down as priors. Change these and re-run. ---
PRIOR = dict(
    tool_life_min=(230, 30),        # "a tool typically lasts about 230 min of cutting, give or take 30"
    tool_shape=(4.0, 1.0),          # Weibull shape: log-normal(log 4, 1), wear-out (rising) failure rate
    overstrain_kminNm=(12.0, 2.0),  # tool rating: wear x torque limit around 12,000 min·Nm, +/- 2,000
    power_low_kW=(3.0, 1.0),        # spindle stalls below ~3 kW
    power_high_kW=(9.5, 1.5),       # drive overloads above ~9.5 kW
    heat_dT_K=(9.0, 1.5),           # cooling fails when tool runs less than ~9 K above air
    heat_rpm=(1400, 150),           # ...and the spindle turns too slowly to shed heat
)
COST_TOOL_CHANGE = 50.0    # EUR, planned tool change (tool + a few minutes of stop)
COST_FAILURE = 1000.0      # EUR, unplanned failure (scrap, repair, downtime)


def load():
    d = pd.read_csv(ROOT / "data" / "ai4i2020.csv", encoding="utf-8-sig")
    d.columns = ["udi", "pid", "type", "air", "proc", "rpm", "torque", "wear",
                 "fail", "TWF", "HDF", "PWF", "OSF", "RNF"]
    d["dT"] = d.proc - d.air
    d["power"] = d.torque * d.rpm * 2 * np.pi / 60 / 1000  # kW
    d["strain"] = d.wear * d.torque / 1000                   # thousand min·Nm
    return d


def tool_lives(d):
    """The rows are consecutive operations: tool wear grows until the tool is changed, then resets.
    Each run is one tool life, ending in a tool-wear failure (TWF) or a planned change (censored)."""
    seg = (d.wear.diff() < 0).cumsum()
    g = d.groupby(seg)
    return pd.DataFrame({"life": g.wear.max(), "failed": g.TWF.last()}).reset_index(drop=True)


def sig(x):
    return 1 / (1 + np.exp(-x))


# Failure probability of one operation, per mode. Works on numpy (draws in columns) and pytensor.
def p_osf(m, strain, t, ip=sig):
    return ip((strain - m["theta"][..., t]) / m["w_s"])


def p_pwf(m, power, ip=sig):
    return ip((m["p_lo"] - power) / m["w_lo"]) + ip((power - m["p_hi"]) / m["w_hi"])


def p_hdf(m, dT, rpm, ip=sig):
    return ip((m["t0"] - dT) / m["w_t"]) * ip((m["r0"] - rpm / 1000) / m["w_r"])


def fit_process(tr):
    P = PRIOR
    t = pd.Categorical(tr.type, categories=TYPES).codes
    with pm.Model():
        mu = pm.Normal("mu_theta", *P["overstrain_kminNm"])
        s = pm.HalfNormal("s_theta", 1.0)
        z = pm.Normal("z_theta", 0, 1, shape=3)
        m = dict(
            theta=pm.Deterministic("theta", mu + s * z),  # one limit per product variant, partially pooled
            w_s=pm.LogNormal("w_s", np.log(0.3), 0.7),
            p_lo=pm.Normal("p_lo", *P["power_low_kW"]), w_lo=pm.LogNormal("w_lo", np.log(0.2), 0.7),
            p_hi=pm.Normal("p_hi", *P["power_high_kW"]), w_hi=pm.LogNormal("w_hi", np.log(0.2), 0.7),
            t0=pm.Normal("t0", *P["heat_dT_K"]), w_t=pm.LogNormal("w_t", np.log(0.2), 0.7),
            r0=pm.Normal("r0", P["heat_rpm"][0] / 1000, P["heat_rpm"][1] / 1000),
            w_r=pm.LogNormal("w_r", np.log(0.02), 0.7),
        )
        ip = pm.math.invlogit
        clip = lambda p: pt.clip(p, 1e-9, 1 - 1e-9)  # noqa: E731
        pm.Bernoulli("osf", logit_p=(tr.strain.to_numpy() - m["theta"][t]) / m["w_s"], observed=tr.OSF.to_numpy())
        pm.Bernoulli("pwf", p=clip(p_pwf(m, tr.power.to_numpy(), ip)), observed=tr.PWF.to_numpy())
        pm.Bernoulli("hdf", p=clip(p_hdf(m, tr.dT.to_numpy(), tr.rpm.to_numpy(), ip)), observed=tr.HDF.to_numpy())
        return pm.sample(1000, tune=1500, chains=2, cores=2, target_accept=0.99,
                         random_seed=SEED, progressbar=False)


def weibull_logp(life, failed, k, lam):
    z = (life / lam) ** k
    return pt.sum(failed * (pt.log(k) - pt.log(lam) + (k - 1) * (pt.log(life) - pt.log(lam))) - z)


def fit_tools(tl, prior_life=PRIOR["tool_life_min"], draws=1000):
    with pm.Model():
        k = pm.LogNormal("k", np.log(PRIOR["tool_shape"][0]), PRIOR["tool_shape"][1])
        lam = pm.TruncatedNormal("lam", *prior_life, lower=50)
        pm.Potential("lik", weibull_logp(tl.life.to_numpy(float), tl.failed.to_numpy(float), k, lam))
        return pm.sample(draws, tune=1500, chains=2, cores=2, target_accept=0.99,
                         random_seed=SEED, progressbar=False)


PROC = ["theta", "w_s", "p_lo", "w_lo", "p_hi", "w_hi", "t0", "w_t", "r0", "w_r"]


def ci(x, digits=3):
    lo, mid, hi = np.percentile(x, [5, 50, 95])
    return {"median": round(float(mid), digits), "lo90": round(float(lo), digits), "hi90": round(float(hi), digits)}


def osf_per_tool(m, ops, R_grid, inc):
    """Expected overstrain failures in one tool life if the tool is changed at R minutes,
    averaged over the operations' torque and product mix (draws x len(R_grid))."""
    w = np.arange(0, R_grid.max() + 1)
    t = pd.Categorical(ops.type, categories=TYPES).codes
    rate = np.zeros((len(m["w_s"]), len(w)))
    for j, wi in enumerate(w):  # mean failure chance of an operation at this wear, per draw
        rate[:, j] = sig((wi * ops.torque.to_numpy() / 1000 - m["theta"][:, t]) / m["w_s"][:, None]).mean(1)
    cum = np.cumsum(rate, axis=1) / inc  # operations per minute of wear = 1 / inc
    return cum[:, R_grid]


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    tl = tool_lives(d)
    rng = np.random.default_rng(SEED)
    test = rng.random(len(d)) < 0.2
    tr, ho = d[~test], d[test]

    f = OUT / "posterior.npz"
    if not f.exists():  # delete results/posterior.npz to refit
        ip, it = fit_process(tr), fit_tools(tl)
        flat = lambda idata, k: idata.posterior[k].to_numpy().reshape(2000, -1).squeeze()  # noqa: E731
        sp, st = az.summary(ip), az.summary(it)
        np.savez(f, **{k: flat(ip, k) for k in PROC}, k=flat(it, "k"), lam=flat(it, "lam"),
                 max_rhat=max(sp.r_hat.max(), st.r_hat.max()), min_ess=min(sp.ess_bulk.min(), st.ess_bulk.min()),
                 divergences=int(ip.sample_stats.diverging.sum() + it.sample_stats.diverging.sum()))
    D = dict(np.load(f))
    m = {k: D[k] for k in PROC}
    m1 = {k: (v[:, None] if v.ndim == 1 else v) for k, v in m.items()}  # draws x operations broadcasting
    m1["theta"] = m["theta"]
    k, lam = D["k"], D["lam"]

    R = {"assumptions": dict(prior=PRIOR, cost_tool_change=COST_TOOL_CHANGE, cost_failure=COST_FAILURE),
         "data": dict(operations=len(d), train=int((~test).sum()), holdout=int(test.sum()),
                      tool_lives=len(tl), tool_failures=int(tl.failed.sum()),
                      failures=d[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum().astype(int).to_dict()),
         "diagnostics": dict(max_rhat=round(float(D["max_rhat"]), 3), min_ess=int(D["min_ess"]),
                             divergences=int(D["divergences"]))}

    # --- Check on held-out operations: predicted vs observed failure counts per mode ---
    th = pd.Categorical(ho.type, categories=TYPES).codes
    pred = {"OSF": p_osf(m1, ho.strain.to_numpy(), th), "PWF": p_pwf(m1, ho.power.to_numpy()),
            "HDF": p_hdf(m1, ho.dT.to_numpy(), ho.rpm.to_numpy())}
    sim = {mode: (rng.random(p.shape) < p).sum(1) for mode, p in pred.items()}  # includes per-operation luck
    R["holdout"] = {mode: dict(observed=int(ho[mode].sum()), predicted=ci(sim[mode], 0)) for mode in pred}
    # ranking power: how many of the held-out failures sit in the 2% of operations flagged as riskiest
    risk = sum(p.mean(0) for p in pred.values())
    top = np.argsort(-risk)[: int(0.02 * len(ho))]
    anyf = ho[["OSF", "PWF", "HDF"]].sum(1).to_numpy() > 0
    R["holdout"]["top2pct_catch"] = dict(caught=int(anyf[top].sum()), total=int(anyf.sum()))

    # --- Learned physical limits vs the engineers' priors ---
    R["limits"] = {f"overstrain_{t}_kminNm": ci(m["theta"][:, i], 2) for i, t in enumerate(TYPES)}
    R["limits"].update(power_low_kW=ci(m["p_lo"], 2), power_high_kW=ci(m["p_hi"], 2),
                       heat_dT_K=ci(m["t0"], 2), heat_rpm=ci(m["r0"] * 1000, 0))

    # --- Tool life and the replacement interval ---
    R_grid = np.arange(100, 261, 2)
    inc = float(d.wear.diff()[lambda x: x > 0].mean())
    ops = d.sample(1000, random_state=SEED)
    osf_tool = osf_per_tool({"theta": m["theta"], "w_s": m["w_s"]}, ops, R_grid, inc)
    p_twf = 1 - np.exp(-(R_grid[None, :] / lam[:, None]) ** k[:, None])
    t_fine = np.arange(0, 261)
    surv = np.exp(-(t_fine[None, :] / lam[:, None]) ** k[:, None])
    used = np.cumsum(surv, axis=1)[:, R_grid]  # expected minutes of cutting per tool, changed at R
    cost_hr = (COST_TOOL_CHANGE + COST_FAILURE * (p_twf + osf_tool)) / (used / 60)
    best = R_grid[np.argmin(np.median(cost_hr, 0))]
    cur = int(np.median(tl.life[tl.failed == 0]))  # what the plant does today: median planned-change wear
    ib, ic = list(R_grid).index(best), list(R_grid).index(cur - cur % 2)
    R["tools"] = dict(life_median=ci(lam * np.log(2) ** (1 / k), 0), shape=ci(k, 1),
                      current_change_at=cur, best_change_at=int(best),
                      cost_per_hour_current=ci(cost_hr[:, ic], 1), cost_per_hour_best=ci(cost_hr[:, ib], 1),
                      saving_per_hour=ci(cost_hr[:, ic] - cost_hr[:, ib], 1),
                      p_twf_at_200=ci(p_twf[:, list(R_grid).index(200)]))

    # Figures
    fig, ax = plt.subplots(figsize=(6, 3.8))
    lo, mid, hi = np.percentile(cost_hr, [5, 50, 95], axis=0)
    ax.fill_between(R_grid, lo, hi, color="#1f4e79", alpha=.2, label="90% credible band")
    ax.plot(R_grid, mid, color="#1f4e79", label="Expected cost")
    ax.axvline(cur, color="#c0392b", ls="--", lw=1, label=f"Today (~{cur} min)")
    ax.set(xlabel="Change tool after (minutes of wear)", ylabel="Cost per hour of cutting (EUR)",
           title="When should the tool be changed?", ylim=(0, np.percentile(hi, 60)))
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "replacement_cost.png", dpi=150); plt.close(fig)

    (OUT / "summary.json").write_text(json.dumps(R, indent=2))
    export_web(d, tl, ho, D, R_grid, osf_tool, inc, pred, R)
    print(json.dumps(R, indent=2))


def export_web(d, tl, ho, D, R_grid, osf_tool, inc, pred, R, S=200):
    """Posterior draws the interactive page (report.qmd) needs, so sliders compute in the browser."""
    r = lambda x, k=4: np.round(np.asarray(x, float), k).tolist()  # noqa: E731
    W = {"prior": PRIOR, "costs": dict(tool=COST_TOOL_CHANGE, failure=COST_FAILURE), "inc": round(inc, 3),
         "tools": dict(life=tl.life.tolist(), failed=tl.failed.astype(int).tolist(),
                       current=R["tools"]["current_change_at"]),
         "weibull": dict(k=r(D["k"][:S], 3), lam=r(D["lam"][:S], 2)),
         "proc": {k: (r(D[k][:S].T, 4) if D[k].ndim == 2 else r(D[k][:S], 4)) for k in PROC},
         "R_grid": R_grid.tolist(), "osf_tool": [r(c, 4) for c in osf_tool[:S].T],
         "holdout": R["holdout"], "diagnostics": R["diagnostics"]}
    # The held-out operations: the what-if sliders shift these operating points
    o = ho
    W["ops"] = dict(type=o.type.tolist(), air=r(o.air, 1), proc=r(o.proc, 1), rpm=o.rpm.tolist(),
                    torque=r(o.torque, 1), wear=o.wear.tolist(),
                    fail=o[["OSF", "PWF", "HDF"]].max(1).astype(int).tolist())
    # Kaplan-Meier estimate of tool survival, to show the model against the raw data
    km, s = [], 1.0
    for t in sorted(tl.life[tl.failed == 1].unique()):
        at_risk, ev = (tl.life >= t).sum(), ((tl.life == t) & (tl.failed == 1)).sum()
        s *= 1 - ev / at_risk
        km.append([int(t), round(s, 4)])
    W["km"] = km
    (OUT / "web.json").write_text(json.dumps(W, separators=(",", ":")))


if __name__ == "__main__":
    main()
