# Industrial case: when should the tool come out?

A Human Intelligence use case. Bayesian failure-risk analysis of a milling process, ending in concrete **"what if"** questions a production or maintenance manager can act on.

## The decision

A milling line must decide **when to change its cutting tools**, **which settings are safe** (speed, torque, cooling) and **which jobs to run on which tools**. Failures are rare, so there are few examples to learn from, and the manager needs to know **how sure** each answer is.

## Data

**AI4I 2020 Predictive Maintenance Dataset**: 10,000 consecutive machining operations with air and process temperature, spindle speed, torque, tool wear, product variant (L/M/H) and five failure modes.

- Source: [UCI Machine Learning Repository, dataset 601](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), [doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licensed CC BY 4.0.
- Citation: S. Matzka (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications.* Third International Conference on Artificial Intelligence for Industries (AI4I), pp. 69–74.
- `data/ai4i2020.csv` is the unmodified file (SHA-256 `59db4f1d…`, 10,000 rows; failure counts TWF 46, HDF 115, PWF 95, OSF 98, RNF 19, as published).
- **The data is synthetic**, generated from documented rules. The page says so, and uses it: the model's learned limits are checked against the true ones.
- Tool wear resets when a tool is changed, so the rows split into **120 tool lives**: 46 end in a tool-wear failure, 74 in a planned change (right-censored).

## Human knowledge in the model

Set in `PRIOR` and the cost constants at the top of `analysis.py`, meant to be changed by the client:

| Assumption | Value |
|---|---|
| Typical tool life | 230 ± 30 min |
| Overstrain rating (wear × torque) | 12,000 ± 2,000 min·Nm |
| Power window | 3.0 ± 1.0 kW to 9.5 ± 1.5 kW |
| Heat: cooling margin / speed limit | 9.0 ± 1.5 K, 1,400 ± 150 rpm |
| Cost of a planned tool change | €50 |
| Cost of an unplanned failure | €1,000 |

## Model

- **Tool life:** Weibull survival model with right censoring (PyMC).
- **Process failures:** soft physical limits (logistic in the physical quantity) for overstrain, power and heat dissipation. Overstrain limits per product variant are partially pooled.
- The process model is fitted on a random 80% of operations; the other 20% are held out to check predictions.

## The interactive page

`report.qmd` renders to a single interactive web page (Quarto + Observable JS). It explains the model in plain language, has a live "engineer meets data" demo (the tool-life model computed on a grid in the browser), compares learned limits to the true ones, checks predictions on held-out data, and answers four what-if questions with sliders, recomputed in the browser from 200 posterior draws (`results/web.json`):

1. **When should the tool be changed?** Cost per hour and failures per 1,000 operations vs change point; cheapest point; latest point under a risk cap with 95% confidence.
2. **What if we run faster, cut harder, or the cooling degrades?** Failures by mode, today vs scenario, per product variant.
3. **Heavy jobs: how long can a worn tool take the load?** Overstrain risk vs wear at a given torque, per variant.
4. **What if we check the riskiest operations before they run?** Share of held-out failures caught vs share of operations flagged.

## Run it

```bash
pip install -r requirements.txt
python analysis.py        # first run fits both models (~5 min); later runs reuse results/posterior.npz
python test_analysis.py   # sanity checks on the saved results
quarto preview report.qmd # the interactive page (needs internet for the chart libraries)
python test_page.py       # optional headless check (pip install playwright; playwright install chromium)
```

The HI homepage imports `report.qmd`, `styles.css` and `results/*.json` from this repo on every publish (see `scripts/import-usecases.sh` there). The "Let's talk" link points to `../about.qmd`, which exists in the homepage repo.

## Caveats

- **Synthetic data:** limits are sharp, so predictions match held-out data almost exactly. Real machine logs are noisier; the model's width parameters exist for that, and its ranges will be wider.
- **Costs are placeholders.** The page lets the reader set their own.
- **Random failures** (0.1% of operations, independent of settings) are not modelled.
