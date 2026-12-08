"""Sanity checks. Run after analysis.py: python test_analysis.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis

R = json.loads((Path(__file__).parent / "results" / "summary.json").read_text())

d = R["diagnostics"]
assert d["max_rhat"] < 1.01 and d["min_ess"] > 400 and d["divergences"] == 0, d

# The data matches the published dataset: 10,000 operations, documented failure counts, 120 tool lives.
assert R["data"]["operations"] == 10000
assert R["data"]["failures"] == {"TWF": 46, "HDF": 115, "PWF": 95, "OSF": 98, "RNF": 19}, R["data"]["failures"]
assert (R["data"]["tool_lives"], R["data"]["tool_failures"]) == (120, 46)

# Held-out failure counts fall inside the predicted range.
for mode in ["OSF", "PWF", "HDF"]:
    h = R["holdout"][mode]
    assert h["predicted"]["lo90"] <= h["observed"] <= h["predicted"]["hi90"], (mode, h)

# The model recovers the limits the dataset's authors documented (inside the 90% range).
truth = {"overstrain_L_kminNm": 11, "overstrain_M_kminNm": 12, "overstrain_H_kminNm": 13,
         "power_low_kW": 3.5, "power_high_kW": 9.0, "heat_dT_K": 8.6, "heat_rpm": 1380}
for k, v in truth.items():
    c = R["limits"][k]
    assert c["lo90"] - 0.01 * v <= v <= c["hi90"] + 0.01 * v, (k, c, v)

# Changing tools earlier than today must cut cost under the default assumptions.
assert R["tools"]["best_change_at"] < R["tools"]["current_change_at"]
assert R["tools"]["saving_per_hour"]["lo90"] > 0

# Tool-life reconstruction on a tiny made-up sequence: two lives, the first ends in a tool failure.
toy = pd.DataFrame({"wear": [0, 5, 10, 0, 3], "TWF": [0, 0, 1, 0, 0]})
tl = analysis.tool_lives(toy)
assert tl.life.tolist() == [10, 3] and tl.failed.tolist() == [1, 0], tl

# Weibull pieces used on the page agree with numpy's Weibull sampler.
rng = np.random.default_rng(0)
k, lam = 5.0, 200.0
x = lam * rng.weibull(k, 200_000)
assert abs((x < 180).mean() - (1 - np.exp(-(180 / lam) ** k))) < 0.005

W = json.loads((Path(__file__).parent / "results" / "web.json").read_text())
assert {"weibull", "proc", "osf_tool", "ops", "km", "tools", "holdout"} <= W.keys()
assert len(W["osf_tool"]) == len(W["R_grid"]) and len(W["osf_tool"][0]) == len(W["weibull"]["k"])
assert len(W["proc"]["theta"]) == 3 and len(W["ops"]["fail"]) == len(W["ops"]["type"])
print("all checks passed")
