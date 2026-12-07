# Model 2 extension: probabilistic (Monte Carlo) LOLE / LOLH / EUE
# Uses the same cleaned 2025 data as Models 1 and 2 (data/eia_clean.csv).
# Run the whole file (python model2_monte_carlo.py) or paste the cells into a notebook.

# %% Cell 1: setup
import numpy as np
import pandas as pd

df = pd.read_csv("data/eia_clean.csv")
loads = {ba: df.loc[df["ba"] == ba, "demand_mw"].dropna().to_numpy(dtype=float)
         for ba in ["PJM", "ERCO"]}

COST  = 93_913    # $/installed MW-yr (PJM Net CONE, ICAP basis). Outages are simulated
                  # explicitly, so the UCAP figure ($118,900) would count them twice.
VOLL  = 10_000    # $/MWh, base case
FOR   = 0.08      # forced outage rate (PJM peak-hour rate, ELCC analysis)
SIGMA = 0.03      # yearly weather / forecast error in load (set to 0 for outages only)
UNIT  = 500       # MW per generating unit (stylized fleet)
YEARS = 1000      # simulated years
SEED  = 42
RMS   = np.arange(-0.04, 0.301, 0.01)   # reserve margins to test

# %% Cell 2: the simulation
def simulate(load, cost=COST, FOR=FOR, sigma=SIGMA, voll=VOLL, years=YEARS, seed=SEED):
    """For each reserve margin, simulate many years and return LOLE (days/yr with any
    shortage), LOLH (shortage hours/yr), EUE (MWh/yr), and total cost ($M/yr)."""
    peak, H = load.max(), len(load)
    n_days  = int(np.ceil(H / 24))      # PJM has 8,759 hours, so round days up
    day     = np.arange(H) // 24
    load_factor = 1 + sigma * np.random.default_rng(seed).standard_normal(years)
    rows = []
    for rm in RMS:
        rng = np.random.default_rng(seed + 1)          # same random numbers for every margin
        N = int(round(peak * (1 + rm) / UNIT))          # number of units installed
        # outages drawn once per day and held for 24 hours, then trimmed to H hours
        avail = np.repeat(rng.binomial(N, 1 - FOR, size=(years, n_days)) * UNIT,
                          24, axis=1)[:, :H]
        short = np.maximum(load[None, :] * load_factor[:, None] - avail, 0)
        hit   = short > 0
        lole  = np.mean([np.unique(day[hit[y]]).size for y in range(years)])
        lolh  = hit.sum(axis=1).mean()
        eue   = short.sum(axis=1).mean()
        total = (cost * N * UNIT + voll * eue) / 1e6
        rows.append((rm, lole, lolh, eue, total))
    r = pd.DataFrame(rows, columns=["reserve_margin", "LOLE_days", "LOLH_hours",
                                    "EUE_MWh", "total_cost_$M"])
    r["cost_vs_min_$M"] = r["total_cost_$M"] - r["total_cost_$M"].min()
    return r

# %% Cell 3: results
theory_hours = COST / (VOLL * (1 - FOR))   # shortage hours/yr the closed form predicts
summary = []
for ba, load in loads.items():
    r = simulate(load)
    cost_min = r.loc[r["total_cost_$M"].idxmin()]
    meets    = r[r["LOLE_days"] <= 0.1]
    summary.append({
        "Market": ba,
        "Cost-minimizing reserve margin": f"{cost_min.reserve_margin:.0%}",
        "LOLH at that margin (hrs/yr)": round(cost_min.LOLH_hours, 1),
        "Theory check (hrs/yr)": round(theory_hours, 1),
        "Reserve margin to meet 1-in-10": f"{meets.reserve_margin.iloc[0]:.0%}" if len(meets) else "> 30%",
    })
summary = pd.DataFrame(summary)
print(summary.to_string(index=False))

# %% Cell 4 (optional): sensitivity
# for FOR_, s, v in [(0.08, 0.0, 1e4), (0.08, 0.04, 1e4), (0.05, 0.03, 1e4),
#                    (0.08, 0.03, 5e3), (0.08, 0.03, 3e4)]:
#     r = simulate(loads["PJM"], FOR=FOR_, sigma=s, voll=v, years=500)
#     print(FOR_, s, v, r.loc[r["total_cost_$M"].idxmin(), "reserve_margin"])
