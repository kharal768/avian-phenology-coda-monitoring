"""
main_analysis.py: main analyses of the paper

    A Compositional Spatio-Temporal Framework for Monitoring Avian Phenology in
    the Pied Flycatcher (Ficedula hypoleuca): Trend Detection, Anomaly Flags and
    Design Limits

Input
    Darwin Core occurrence export of the Finnish Bird Ringing and Recovery
    Database (TIPU), FinBIF/GBIF.org (https://doi.org/10.15468/kht1r3, CC BY 4.0);
    download snapshot https://doi.org/10.15468/dl.znjjzb. The file path is read
    from the environment variable FLYCATCHER_RAW (default data/raw/flycatcher_finland.txt).

What it does
    Filters adult spring records (April and May, 1990-2022), builds the
    three-part compositional phenology encoding and ILR coordinates, fits the
    regional lag model, runs the Phase I (retrospective) and Phase II
    (reference-period) Hotelling T^2 analyses, the trend analyses (median,
    extreme-value and quantile regression for first arrival), all sensitivity
    analyses, and the model-based null simulation for flag counts.

Output (directory OUTPUT_DIR, default outputs/)
    CSV tables and summary_numbers.json (every number quoted from these analyses)
    and Figures 1 to 6 as PNG.

Run this script before design_analyses.py.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from numpy.linalg import lstsq, inv, det
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.covariance import MinCovDet
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools.sm_exceptions import IterationLimitWarning

warnings.filterwarnings("ignore", category=IterationLimitWarning)

RAW_FILE = os.environ.get("FLYCATCHER_RAW", os.path.join("data", "raw", "flycatcher_finland.txt"))
YEAR_START = 1990
YEAR_END = 2022
ALPHA_SPC = 0.005          # per-observation false-alarm rate, nominal in-control ARL of 200
ALPHA_TEST = 0.05          # conventional level used for the comparison charts and tests
REF_END = 2005             # last year of the Phase I reference period
DELTA = 0.65               # multiplicative zero-replacement constant (Martin-Fernandez et al. 2003)
N_SIM = 4000
N_BOOT = 300
SEED = 20240607
OUTDIR = os.environ.get("OUTPUT_DIR", "outputs")
os.makedirs(OUTDIR, exist_ok=True)

REGIONS = ["South", "Central", "North"]
PALETTE = {"South": "#0072B2", "Central": "#E69F00", "North": "#009E73"}
S = {}


def lat_band(lat):
    if lat < 61.5:
        return "South"
    if lat < 64.5:
        return "Central"
    return "North"


def ilr_transform(comp):
    clr = np.log(comp) - np.log(comp).mean(axis=1, keepdims=True)
    z = np.zeros((comp.shape[0], 2))
    for i in range(2):
        n = 3 - i
        z[:, i] = np.sqrt((n - 1) / n) * (clr[:, i] - clr[:, i + 1:].mean(axis=1))
    return z


def multiplicative_replacement(counts, delta=DELTA):
    out = np.zeros(counts.shape, dtype=float)
    for i, row in enumerate(counts):
        props = row / row.sum()
        zeros = props == 0
        if zeros.any():
            fill = delta / row.sum()
            props = props.copy()
            props[zeros] = fill
            props[~zeros] *= (1 - zeros.sum() * fill) / props[~zeros].sum()
        out[i] = props
    return out


def additive_replacement(counts, pseudo):
    shifted = counts + pseudo
    return shifted / shifted.sum(axis=1, keepdims=True)


def count_table(records, cuts):
    window = np.where(records["doy"] < cuts[0], "early", np.where(records["doy"] < cuts[1], "mid", "late"))
    tab = records.assign(window=window).groupby(["year", "region", "window"]).size().unstack(fill_value=0)
    for col in ["early", "mid", "late"]:
        if col not in tab.columns:
            tab[col] = 0
    tab = tab[["early", "mid", "late"]].reset_index()
    tab["total"] = tab[["early", "mid", "late"]].sum(axis=1)
    return tab


def ilr_table(tab, method="mult", delta=DELTA, pseudo=1.0):
    raw = tab[["early", "mid", "late"]].values.astype(float)
    comp = multiplicative_replacement(raw, delta) if method == "mult" else additive_replacement(raw, pseudo)
    z = ilr_transform(comp)
    out = tab[["year", "region", "total"]].copy()
    out["z1"], out["z2"] = z[:, 0], z[:, 1]
    return out


def lag_frame(ilr_df):
    p1 = ilr_df.pivot(index="year", columns="region", values="z1")
    p2 = ilr_df.pivot(index="year", columns="region", values="z2")
    years = sorted(ilr_df["year"].unique())
    rows = []
    for t in range(1, len(years)):
        prev, cur = years[t - 1], years[t]
        for s in REGIONS:
            others = [r for r in REGIONS if r != s]
            rows.append({"year": cur, "region": s,
                         "own1": p1.loc[prev, s], "own2": p2.loc[prev, s],
                         "nb1": p1.loc[prev, others].mean(), "nb2": p2.loc[prev, others].mean(),
                         "y1": p1.loc[cur, s], "y2": p2.loc[cur, s]})
    frame = pd.DataFrame(rows)
    frame["dN"] = (frame["region"] == "North").astype(float)
    frame["dS"] = (frame["region"] == "South").astype(float)
    return frame


COLUMNS = {"temporal": ["own1", "own2"],
           "lag": ["own1", "own2", "nb1", "nb2"],
           "dummy": ["dN", "dS", "own1", "own2"],
           "dummy_lag": ["dN", "dS", "own1", "own2", "nb1", "nb2"]}


def design(frame, kind):
    cols = COLUMNS[kind]
    return np.column_stack([np.ones(len(frame))] + [frame[c].values for c in cols]), cols


def fit_model(frame, kind):
    X, _ = design(frame, kind)
    Y = frame[["y1", "y2"]].values
    B = lstsq(X, Y, rcond=None)[0]
    return B, Y - X @ B, X


def phase1_limit(n, p, alpha):
    return (n - 1) ** 2 / n * stats.beta.ppf(1 - alpha, p / 2, (n - p - 1) / 2)


def phase1_pvalue(t2, n, p):
    return 1 - stats.beta.cdf(t2 * n / (n - 1) ** 2, p / 2, (n - p - 1) / 2)


def phase2_limit(n, p, alpha):
    return p * (n + 1) * (n - 1) / (n * (n - p)) * stats.f.ppf(1 - alpha, p, n - p)


def hotelling(resid, center, cov):
    d = resid - center
    return np.einsum("ij,jk,ik->i", d, inv(cov), d)


def step_up(pvals, thresholds):
    order = np.sort(pvals)
    hit = np.where(order <= thresholds)[0]
    return 0 if len(hit) == 0 else int(hit.max() + 1)


def wilks_test(E_full, k_full, E_red, k_red, n, p=2):
    v, q = n - k_full, k_full - k_red
    lam = det(E_full) / det(E_red)
    w = v - (p - q + 1) / 2
    t = np.sqrt((p * p * q * q - 4) / (p * p + q * q - 5)) if p * p + q * q - 5 > 0 else 1.0
    df1 = p * q
    df2 = w * t - (p * q - 2) / 2
    F = (1 - lam ** (1 / t)) / lam ** (1 / t) * df2 / df1
    return {"wilks_lambda": float(lam), "F": float(F), "df1": float(df1), "df2": float(df2),
            "p": float(1 - stats.f.cdf(F, df1, df2))}


def loyo_rmse(frame, kind):
    errs = []
    for yr in frame["year"].unique():
        train, test = frame[frame["year"] != yr], frame[frame["year"] == yr]
        Xtr, _ = design(train, kind)
        B = lstsq(Xtr, train[["y1", "y2"]].values, rcond=None)[0]
        Xte, _ = design(test, kind)
        errs.append((test[["y1", "y2"]].values - Xte @ B) ** 2)
    return np.sqrt(np.vstack(errs).mean(axis=0))


def mardia(resid):
    n, p = resid.shape
    c = resid - resid.mean(axis=0)
    m = c @ inv(np.cov(resid.T, bias=True)) @ c.T
    b1 = np.sum(m ** 3) / n ** 2
    b2 = np.mean(np.diag(m) ** 2)
    skew_p = 1 - stats.chi2.cdf(n * b1 / 6, p * (p + 1) * (p + 2) / 6)
    kurt_z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {"b1p": float(b1), "skew_chi2": float(n * b1 / 6), "skew_p": float(skew_p),
            "b2p": float(b2), "kurt_z": float(kurt_z), "kurt_p": float(2 * (1 - stats.norm.cdf(abs(kurt_z))))}


# data

df = pd.read_csv(RAW_FILE, sep="\t", low_memory=False, encoding="latin-1", quoting=3)
fi = df[df["countryCode"] == "FI"].copy()
fi["when"] = pd.to_datetime(fi["eventDate"], errors="coerce", utc=True)
fi["year"] = fi["when"].dt.year
fi["month"] = fi["when"].dt.month
fi["doy"] = fi["when"].dt.dayofyear
arrival = fi[(fi["lifeStage"] == "adult") & (fi["month"].isin([4, 5]))].copy()
arrival = arrival.dropna(subset=["decimalLatitude", "decimalLongitude"])
arrival = arrival[(arrival["year"] >= YEAR_START) & (arrival["year"] <= YEAR_END)].copy()
arrival["region"] = arrival["decimalLatitude"].apply(lat_band)
arrival["yc"] = arrival["year"] - arrival["year"].mean()
S["records"] = {"raw": len(df), "finland": len(fi), "filtered": len(arrival)}
print(S["records"])

# national and regional trends (median is the primary response; effort adjustment is a sensitivity check)

national = arrival.groupby("year").agg(n_records=("doy", "size"), first_arrival_doy=("doy", "min"),
                                       median_arrival_doy=("doy", "median")).reset_index()
national.to_csv(f"{OUTDIR}/flycatcher_national_{YEAR_START}_{YEAR_END}.csv", index=False)
yrs = national["year"].values.astype(float)
yc = yrs - yrs.mean()
sxx = np.sum(yc ** 2)
tcrit = stats.t.ppf(0.975, len(yrs) - 2)


def simple_trend(y):
    fit = stats.linregress(yrs, y)
    return {"slope": fit.slope, "se": fit.stderr, "r": fit.rvalue, "p": fit.pvalue,
            "ci_lo": fit.slope - tcrit * fit.stderr, "ci_hi": fit.slope + tcrit * fit.stderr}


S["median_trend"] = simple_trend(national["median_arrival_doy"].values)
S["first_arrival_ols"] = simple_trend(national["first_arrival_doy"].values)
S["effort_trend"] = simple_trend(national["n_records"].values.astype(float))
ts = stats.theilslopes(national["median_arrival_doy"].values, yrs)
S["median_theil_sen"] = {"slope": ts[0], "ci_lo": ts[2], "ci_hi": ts[3]}
res_med = national["median_arrival_doy"].values - (stats.linregress(yrs, national["median_arrival_doy"].values).intercept
                                                  + S["median_trend"]["slope"] * yrs)
S["median_trend"]["dw"] = float(durbin_watson(res_med))
S["median_trend"]["lag1_autocorr"] = float(np.corrcoef(res_med[1:], res_med[:-1])[0, 1])
resid_sd = np.sqrt(np.sum(res_med ** 2) / (len(yrs) - 2))
S["mde"] = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * resid_sd / np.sqrt(sxx))
S["median_trend"]["residual_sd"] = float(resid_sd)

nat = national.assign(yc=yc, effort=national["n_records"].astype(float))
adj = smf.ols("median_arrival_doy ~ yc + effort", nat).fit()
ci = adj.conf_int()
S["median_effort_adjusted"] = {
    "intercept": adj.params["Intercept"], "intercept_se": adj.bse["Intercept"],
    "intercept_ci": ci.loc["Intercept"].tolist(), "intercept_p": adj.pvalues["Intercept"],
    "year": adj.params["yc"], "year_se": adj.bse["yc"], "year_ci": ci.loc["yc"].tolist(), "year_p": adj.pvalues["yc"],
    "effort": adj.params["effort"], "effort_se": adj.bse["effort"], "effort_ci": ci.loc["effort"].tolist(),
    "effort_p": adj.pvalues["effort"],
    "vif": float(1 / (1 - np.corrcoef(yrs, nat["effort"])[0, 1] ** 2))}

regional_rows = []
region_med = arrival.groupby(["year", "region"]).agg(med=("doy", "median"), n=("doy", "size")).reset_index()
region_med["yc"] = region_med["year"] - region_med["year"].mean()
for region in REGIONS:
    sub = region_med[region_med["region"] == region]
    fit = stats.linregress(sub["year"], sub["med"])
    ols_adj = smf.ols("med ~ yc + n", sub).fit()
    adj_ci = ols_adj.conf_int().loc["yc"]
    regional_rows.append({"region": region, "n_years": len(sub), "slope_raw": fit.slope, "se_raw": fit.stderr,
                          "r_raw": fit.rvalue, "p_raw": fit.pvalue,
                          "ci_lo_raw": fit.slope - tcrit * fit.stderr, "ci_hi_raw": fit.slope + tcrit * fit.stderr,
                          "slope_adj": ols_adj.params["yc"], "ci_lo_adj": adj_ci[0], "ci_hi_adj": adj_ci[1],
                          "p_adj": ols_adj.pvalues["yc"],
                          "vif": 1 / (1 - np.corrcoef(sub["year"], sub["n"])[0, 1] ** 2)})
regional = pd.DataFrame(regional_rows)
regional.to_csv(f"{OUTDIR}/regional_trends.csv", index=False)
S["regional_trends"] = regional.to_dict(orient="records")
inter = smf.ols("med ~ C(region) * yc", region_med).fit().compare_f_test(smf.ols("med ~ C(region) + yc", region_med).fit())
S["regional_slope_heterogeneity"] = {"F": float(inter[0]), "p": float(inter[1]), "df": float(inter[2])}
S["regional_min_counts"] = int(region_med["n"].min())

# first arrival: extreme-value (GEV) regression for the annual minimum, with sampling effort entering through log n


def gev_nll(theta, y, X, gumbel):
    k = X.shape[1]
    mu, log_s = X @ theta[:k], theta[k]
    s = np.exp(log_s)
    xi = 0.0 if gumbel else theta[k + 1]
    if abs(xi) < 1e-8:
        z = (y - mu) / s
        return np.sum(log_s + z + np.exp(-z))
    t = 1 + xi * (y - mu) / s
    if np.any(t <= 0):
        return 1e10
    return np.sum(log_s + (1 + 1 / xi) * np.log(t) + t ** (-1 / xi))


def gev_fit(y, X, gumbel=False, starts=(-0.2, 0.0, 0.2)):
    b0 = lstsq(X, y, rcond=None)[0]
    s0 = np.log(np.std(y - X @ b0) * np.sqrt(6) / np.pi)
    best = None
    for xi0 in ([0.0] if gumbel else starts):
        theta = np.r_[b0, s0] if gumbel else np.r_[b0, s0, xi0]
        for _ in range(2):
            sol = minimize(gev_nll, theta, args=(y, X, gumbel), method="Nelder-Mead",
                           options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
            theta = sol.x
        if best is None or sol.fun < best.fun:
            best = sol
    return best


neg_min = -national["first_arrival_doy"].values.astype(float)
log_n = np.log(national["n_records"].values.astype(float))
log_n = log_n - log_n.mean()
one = np.ones(len(neg_min))
designs = {"null": one[:, None], "year": np.column_stack([one, yc]), "effort": np.column_stack([one, log_n]),
           "year_effort": np.column_stack([one, yc, log_n])}
gev = {(g, k): gev_fit(neg_min, X, gumbel=g) for g in (False, True) for k, X in designs.items()}


def lr_test(reduced, full):
    stat = 2 * (gev[reduced].fun - gev[full].fun)
    return float(stat), float(1 - stats.chi2.cdf(stat, 1))


def profile_ci(key, col, grid):
    gumbel = key[0]
    X = designs[key[1]]
    keep = [j for j in range(X.shape[1]) if j != col]
    best = gev[key].fun
    inside = []
    for b in grid:
        sol = gev_fit(neg_min - b * X[:, col], X[:, keep], gumbel=gumbel, starts=(0.0,))
        if 2 * (sol.fun - best) < 3.841:
            inside.append(b)
    return min(inside), max(inside)


grid = np.arange(-0.80, 0.80, 0.01)
gev_rows = []
for label, key, red_year, red_eff in [("GEV, year only", (False, "year"), (False, "null"), None),
                                      ("GEV, year + log n", (False, "year_effort"), (False, "effort"), (False, "year")),
                                      ("Gumbel, year only", (True, "year"), (True, "null"), None),
                                      ("Gumbel, year + log n", (True, "year_effort"), (True, "effort"), (True, "year"))]:
    fit = gev[key]
    k = designs[key[1]].shape[1]
    lo, hi = profile_ci(key, 1, grid)
    row = {"model": label, "year_slope_days_per_year": -fit.x[1], "ci_lo": -hi, "ci_hi": -lo,
           "year_lr_p": lr_test(red_year, key)[1], "shape_xi": np.nan if key[0] else fit.x[-1],
           "scale": float(np.exp(fit.x[k])), "nll": fit.fun}
    if red_eff is not None:
        row["effort_days_per_ln_record"] = -fit.x[2]
        row["effort_lr_p"] = lr_test(red_eff, key)[1]
    gev_rows.append(row)
gev_table = pd.DataFrame(gev_rows)
gev_table.to_csv(f"{OUTDIR}/first_arrival_gev.csv", index=False)
S["first_arrival_gev"] = gev_table.to_dict(orient="records")
S["gev_gumbel_test_p"] = lr_test((True, "year_effort"), (False, "year_effort"))[1]
S["effort_vs_year_correlation"] = float(np.corrcoef(yrs, np.log(national["n_records"]))[0, 1])
S["min_vs_logn_spearman"] = [float(v) for v in stats.spearmanr(national["first_arrival_doy"], national["n_records"])]

# quantile regression on individual records, region-adjusted, with year-block bootstrap

rng = np.random.default_rng(SEED)
year_groups = {y: g for y, g in arrival.groupby("year")}
year_list = np.array(sorted(year_groups))


def quantile_slope(frame, tau):
    return smf.quantreg("doy ~ yc + C(region)", frame).fit(q=tau, max_iter=5000).params["yc"]


quant_rows = []
for tau in (0.05, 0.50):
    slope_q = quantile_slope(arrival, tau)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(year_list, len(year_list), replace=True)
        boots.append(quantile_slope(pd.concat([year_groups[y] for y in pick]), tau))
    boots = np.array(boots)
    se_q = boots.std(ddof=1)
    quant_rows.append({"tau": tau, "slope": slope_q, "boot_se": se_q,
                       "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5),
                       "p": 2 * (1 - stats.norm.cdf(abs(slope_q) / se_q))})
quant_table = pd.DataFrame(quant_rows)
quant_table.to_csv(f"{OUTDIR}/quantile_regression.csv", index=False)
S["quantile_regression"] = quant_table.to_dict(orient="records")

# compositional encoding

cuts = arrival["doy"].quantile([1 / 3, 2 / 3]).values
S["tertile_cutoffs"] = [float(c) for c in cuts]
tab = count_table(arrival, cuts)
tab.to_csv(f"{OUTDIR}/flycatcher_regional_composition_{YEAR_START}_{YEAR_END}.csv", index=False)
raw_counts = tab[["early", "mid", "late"]].values.astype(float)
zero_rows = (raw_counts == 0).any(axis=1)
shrink = np.abs(additive_replacement(raw_counts, 1.0) - raw_counts / raw_counts.sum(axis=1, keepdims=True)).max(axis=1)
S["zero_replacement"] = {
    "cells": len(tab), "cells_with_zero": int(zero_rows.sum()),
    "zero_cells_by_region": tab[zero_rows]["region"].value_counts().to_dict(),
    "cells_below_30": int((tab["total"] < 30).sum()), "min_cell_total": int(tab["total"].min()),
    "max_shift_add1_overall": float(shrink.max()), "median_shift_add1_overall": float(np.median(shrink)),
    "max_shift_add1_cells_below_30": float(shrink[tab["total"] < 30].max()),
    "max_shift_add1_n17": float(shrink[tab["total"] == 17].max())}

primary_ilr = ilr_table(tab, "mult")
primary_ilr.to_csv(f"{OUTDIR}/flycatcher_ilr_coordinates_{YEAR_START}_{YEAR_END}.csv", index=False)
frame = lag_frame(primary_ilr)
n_obs = len(frame)
S["n_obs"] = n_obs

# regional lag model: dummy-variable specification, neighbour-lag extension, model comparison

B, R, X = fit_model(frame, "dummy")
frame["resid1"], frame["resid2"] = R[:, 0], R[:, 1]
coef_rows = []
for j, resp in enumerate(["z1", "z2"]):
    ols = smf.ols(f"y{j + 1} ~ dN + dS + own1 + own2", frame).fit()
    clustered = smf.ols(f"y{j + 1} ~ dN + dS + own1 + own2", frame).fit(cov_type="cluster", cov_kwds={"groups": frame["year"]})
    ci = ols.conf_int()
    for name, label in [("Intercept", "alpha_C"), ("dN", "gamma_N"), ("dS", "gamma_S"), ("own1", "own lag z1"), ("own2", "own lag z2")]:
        coef_rows.append({"response": resp, "term": label, "coef": ols.params[name], "se": ols.bse[name],
                          "ci_lo": ci.loc[name, 0], "ci_hi": ci.loc[name, 1], "p": ols.pvalues[name],
                          "p_year_clustered": clustered.pvalues[name], "r2": ols.rsquared})
coef_table = pd.DataFrame(coef_rows)
coef_table.to_csv(f"{OUTDIR}/dummy_model_coefficients.csv", index=False)
S["dummy_coefficients"] = coef_rows


def sscp(kind):
    Xk, _ = design(frame, kind)
    Yk = frame[["y1", "y2"]].values
    Rk = Yk - Xk @ lstsq(Xk, Yk, rcond=None)[0]
    return Rk.T @ Rk, Xk.shape[1]


E_t, k_t = sscp("temporal")
E_d, k_d = sscp("dummy")
E_f, k_f = sscp("dummy_lag")
S["wilks_regions"] = wilks_test(E_d, k_d, E_t, k_t, n_obs)
S["wilks_neighbour_given_regions"] = wilks_test(E_f, k_f, E_d, k_d, n_obs)

comparison = []
for kind, label in [("temporal", "Temporal only"), ("lag", "Neighbour lag (SLAR-type)"),
                    ("dummy", "Regional dummies + own lag"), ("dummy_lag", "Regional dummies + own lag + neighbour lag")]:
    Xk, cols = design(frame, kind)
    Yk = frame[["y1", "y2"]].values
    Rk = Yk - Xk @ lstsq(Xk, Yk, rcond=None)[0]
    cv = loyo_rmse(frame, kind)
    for j, resp in enumerate(["z1", "z2"]):
        comparison.append({"coordinate": resp, "model": label, "k": Xk.shape[1],
                           "aic": n_obs * np.log(np.sum(Rk[:, j] ** 2) / n_obs) + 2 * Xk.shape[1], "cv_rmse": cv[j]})
comparison = pd.DataFrame(comparison)
comparison.to_csv(f"{OUTDIR}/model_comparison.csv", index=False)
S["model_comparison"] = comparison.to_dict(orient="records")

# residual diagnostics for the primary and the neighbour-lag specifications


def autocorrelation(frame_in, kind):
    Bk, Rk, _ = fit_model(frame_in, kind)
    tmp = frame_in.assign(r1=Rk[:, 0], r2=Rk[:, 1])
    out = {"dw": {}, "pooled": {}}
    for s in REGIONS:
        sub = tmp[tmp["region"] == s].sort_values("year")
        out["dw"][s] = [float(durbin_watson(sub["r1"])), float(durbin_watson(sub["r2"]))]
    for c in ["r1", "r2"]:
        num = den = 0.0
        for s in REGIONS:
            x = tmp[tmp["region"] == s].sort_values("year")[c].values
            x = x - x.mean()
            num += np.sum(x[1:] * x[:-1])
            den += np.sum(x * x)
        rho = num / den
        z = rho * np.sqrt(len(tmp))
        out["pooled"][c] = {"rho": float(rho), "z": float(z), "p": float(2 * (1 - stats.norm.cdf(abs(z))))}
    return out


S["autocorr_dummy"] = autocorrelation(frame, "dummy")
S["autocorr_lag"] = autocorrelation(frame, "lag")
S["resid_sd_by_region"] = frame.groupby("region")[["resid1", "resid2"]].std().to_dict()
S["mardia"] = mardia(R)
S["shapiro"] = {"z1": [float(v) for v in stats.shapiro(R[:, 0])], "z2": [float(v) for v in stats.shapiro(R[:, 1])]}
mu_hat, cov_hat = R.mean(axis=0), np.cov(R.T)
frame["T2"] = hotelling(R, mu_hat, cov_hat)
d2 = np.sort(frame["T2"].values)
S["qq_correlation"] = float(np.corrcoef(d2, stats.chi2.ppf((np.arange(1, n_obs + 1) - 0.5) / n_obs, 2))[0, 1])

# Phase I (retrospective) chart with the beta-distribution limit

frame["p_value"] = phase1_pvalue(frame["T2"].values, n_obs, 2)
ucl_spc = phase1_limit(n_obs, 2, ALPHA_SPC)
ucl_test = phase1_limit(n_obs, 2, ALPHA_TEST)
frame["UCL_alpha005"], frame["UCL_alpha05"] = ucl_spc, ucl_test
frame["flag_alpha005"] = frame["T2"] > ucl_spc
frame["flag_alpha05"] = frame["T2"] > ucl_test
harmonic = np.sum(1 / np.arange(1, n_obs + 1))
ps = frame["p_value"].values
k_all = np.arange(1, n_obs + 1)
S["phase1"] = {
    "n": n_obs, "ucl_alpha005": float(ucl_spc), "ucl_alpha05": float(ucl_test),
    "ucl_alpha0027": float(phase1_limit(n_obs, 2, 0.0027)),
    "flags_alpha005": int(frame["flag_alpha005"].sum()), "flags_alpha05": int(frame["flag_alpha05"].sum()),
    "flags_alpha0027": int((frame["T2"] > phase1_limit(n_obs, 2, 0.0027)).sum()),
    "f_based_limit_alpha05": float(2 * (n_obs - 1) / (n_obs - 2) * stats.f.ppf(0.95, 2, n_obs - 2)),
    "harmonic_sum": float(harmonic),
    "bonferroni": int((ps < ALPHA_TEST / n_obs).sum()),
    "bh": step_up(ps, k_all / n_obs * ALPHA_TEST),
    "by": step_up(ps, k_all / (n_obs * harmonic) * ALPHA_TEST)}
ranked = frame.sort_values("T2", ascending=False)
ranked = ranked.merge(primary_ilr[["year", "region", "total"]], on=["year", "region"])
ranked[["year", "region", "total", "T2", "p_value", "flag_alpha005", "flag_alpha05"]].to_csv(
    f"{OUTDIR}/phase1_t2_ranked.csv", index=False)
frame.to_csv(f"{OUTDIR}/flycatcher_t2_results_{YEAR_START}_{YEAR_END}.csv", index=False)
S["phase1_top"] = ranked.head(10)[["year", "region", "total", "T2", "p_value"]].to_dict(orient="records")

# Phase II: reference period, then new observations monitored with the F-based limit


def phase2(ref_end, alpha, cut_from_reference=True):
    ref_records = arrival[arrival["year"] <= ref_end]
    cut = (ref_records if cut_from_reference else arrival)["doy"].quantile([1 / 3, 2 / 3]).values
    ilr_p2 = ilr_table(count_table(arrival, cut), "mult")
    fr = lag_frame(ilr_p2)
    ref, new = fr[fr["year"] <= ref_end], fr[fr["year"] > ref_end]
    Xr, _ = design(ref, "dummy")
    Br = lstsq(Xr, ref[["y1", "y2"]].values, rcond=None)[0]
    Rr = ref[["y1", "y2"]].values - Xr @ Br
    n_ref = len(Rr)
    center, cov = Rr.mean(axis=0), Rr.T @ Rr / (n_ref - 1)
    Xn, _ = design(new, "dummy")
    Rn = new[["y1", "y2"]].values - Xn @ Br
    t2n = hotelling(Rn, center, cov)
    limit = phase2_limit(n_ref, 2, alpha)
    out = new[["year", "region"]].copy()
    out["T2"], out["UCL"], out["flag"] = t2n, limit, t2n > limit
    out = out.merge(primary_ilr[["year", "region", "total"]], on=["year", "region"])
    return n_ref, limit, out, cut


n_ref, ucl_p2, p2, p2_cut = phase2(REF_END, ALPHA_SPC)
_, ucl_p2_05, p2_05, _ = phase2(REF_END, ALPHA_TEST)
p2.to_csv(f"{OUTDIR}/phase2_monitoring_results.csv", index=False)
S["phase2"] = {"ref_end": REF_END, "n_ref": n_ref, "n_monitored": len(p2), "ucl_alpha005": float(ucl_p2),
               "ucl_alpha05": float(ucl_p2_05), "flags_alpha005": int(p2["flag"].sum()), "flags_alpha05": int(p2_05["flag"].sum()),
               "cutoffs": [float(c) for c in p2_cut],
               "flagged": p2[p2["flag"]][["year", "region", "total", "T2"]].to_dict(orient="records"),
               "reference_sensitivity": []}
for ref_end_alt in (2002, 2005, 2008):
    n_alt, lim_alt, out_alt, _ = phase2(ref_end_alt, ALPHA_SPC)
    S["phase2"]["reference_sensitivity"].append({
        "ref_end": ref_end_alt, "n_ref": n_alt, "n_monitored": len(out_alt), "ucl": float(lim_alt), "flags": int(out_alt["flag"].sum()),
        "flagged": out_alt[out_alt["flag"]][["year", "region", "T2"]].round(2).values.tolist()})
pd.DataFrame([{"ref_end": r["ref_end"], "n_ref": r["n_ref"], "n_monitored": r["n_monitored"], "ucl": r["ucl"], "flags": r["flags"]}
              for r in S["phase2"]["reference_sensitivity"]]).to_csv(f"{OUTDIR}/phase2_reference_sensitivity.csv", index=False)

# sensitivity variants of the Phase I chart


def variant_flags(frame_v, kind="dummy", robust=False, by_region=False):
    Bv, Rv, _ = fit_model(frame_v, kind)
    if by_region:
        t2v = np.zeros(len(Rv))
        limits = {}
        for s in REGIONS:
            idx = (frame_v["region"] == s).values
            ns = idx.sum()
            t2v[idx] = hotelling(Rv[idx], Rv[idx].mean(axis=0), np.cov(Rv[idx].T))
            limits[s] = (phase1_limit(ns, 2, ALPHA_SPC), phase1_limit(ns, 2, ALPHA_TEST))
        lim_spc = np.array([limits[s][0] for s in frame_v["region"]])
        lim_test = np.array([limits[s][1] for s in frame_v["region"]])
    elif robust:
        mcd = MinCovDet(support_fraction=0.75, random_state=42).fit(Rv)
        t2v = hotelling(Rv, mcd.location_, mcd.covariance_)
        lim_spc = stats.chi2.ppf(1 - ALPHA_SPC, 2)
        lim_test = stats.chi2.ppf(1 - ALPHA_TEST, 2)
    else:
        t2v = hotelling(Rv, Rv.mean(axis=0), np.cov(Rv.T))
        lim_spc, lim_test = phase1_limit(len(Rv), 2, ALPHA_SPC), phase1_limit(len(Rv), 2, ALPHA_TEST)
    out = frame_v[["year", "region"]].copy()
    out["T2"], out["flag_alpha005"], out["flag_alpha05"] = t2v, t2v > lim_spc, t2v > lim_test
    return out


slope_all = stats.linregress(arrival["year"], arrival["doy"]).slope
detrended = arrival.assign(doy=arrival["doy"] - slope_all * (arrival["year"] - arrival["year"].mean()))
cuts_dt = detrended["doy"].quantile([1 / 3, 2 / 3]).values
frame_dt = lag_frame(ilr_table(count_table(detrended, cuts_dt), "mult"))

variants = {
    "primary": variant_flags(frame),
    "mcd": variant_flags(frame, robust=True),
    "region_specific": variant_flags(frame, by_region=True),
    "additive_1": variant_flags(lag_frame(ilr_table(tab, "add", pseudo=1.0))),
    "additive_0.5": variant_flags(lag_frame(ilr_table(tab, "add", pseudo=0.5))),
    "detrended": variant_flags(frame_dt),
    "neighbour_lag_model": variant_flags(frame, kind="lag"),
}
wide = frame[["year", "region"]].merge(primary_ilr[["year", "region", "total"]], on=["year", "region"])
for name, v in variants.items():
    wide = wide.merge(v.rename(columns={"T2": f"T2_{name}", "flag_alpha005": f"flag005_{name}",
                                        "flag_alpha05": f"flag05_{name}"}), on=["year", "region"])
flag005_cols = [c for c in wide.columns if c.startswith("flag005_")]
flag05_cols = [c for c in wide.columns if c.startswith("flag05_")]
wide["any_alpha005"] = wide[flag005_cols].any(axis=1)
wide["any_alpha05"] = wide[flag05_cols].any(axis=1)
wide.to_csv(f"{OUTDIR}/sensitivity_all_variants.csv", index=False)
S["variants"] = {name: {"flags_alpha005": int(v["flag_alpha005"].sum()), "flags_alpha05": int(v["flag_alpha05"].sum())}
                 for name, v in variants.items()}
S["variant_union_alpha005"] = wide[wide["any_alpha005"]].sort_values("T2_primary", ascending=False).round(3).to_dict(orient="records")
S["variant_union_alpha05_count"] = int(wide["any_alpha05"].sum())
S["variant_union_alpha05"] = wide[wide["any_alpha05"]].sort_values("T2_primary", ascending=False)[
    ["year", "region", "total"] + flag05_cols].to_dict(orient="records")

# zero-replacement sensitivity

zr_rows = []
for label, kwargs in [("multiplicative, delta=0.10/n", {"method": "mult", "delta": 0.10}),
                      ("multiplicative, delta=0.50/n", {"method": "mult", "delta": 0.50}),
                      ("multiplicative, delta=0.65/n (primary)", {"method": "mult", "delta": 0.65}),
                      ("multiplicative, delta=1.00/n", {"method": "mult", "delta": 1.00}),
                      ("additive, pseudo-count 1/3", {"method": "add", "pseudo": 1 / 3}),
                      ("additive, pseudo-count 0.5", {"method": "add", "pseudo": 0.5}),
                      ("additive, pseudo-count 1", {"method": "add", "pseudo": 1.0})]:
    fz = lag_frame(ilr_table(tab, **kwargs))
    _, Rz, _ = fit_model(fz, "dummy")
    t2z = hotelling(Rz, Rz.mean(axis=0), np.cov(Rz.T))
    zr_rows.append({"replacement": label, "flags_alpha005": int((t2z > ucl_spc).sum()), "flags_alpha05": int((t2z > ucl_test).sum()),
                    "max_T2": float(t2z.max()),
                    "flagged_alpha005": "; ".join(f"{int(y)} {r}" for y, r in zip(fz["year"][t2z > ucl_spc], fz["region"][t2z > ucl_spc]))})
zr = pd.DataFrame(zr_rows)
zr.to_csv(f"{OUTDIR}/zero_replacement_sensitivity.csv", index=False)
S["zero_replacement_sensitivity"] = zr_rows

# null distribution of flag counts under serial and cross-regional dependence (model-based simulation)

Z = np.stack([primary_ilr.pivot(index="year", columns="region", values="z1")[REGIONS].values,
              primary_ilr.pivot(index="year", columns="region", values="z2")[REGIONS].values], axis=2)
n_years = Z.shape[0]
d_north = np.array([0.0, 0.0, 1.0])
d_south = np.array([1.0, 0.0, 0.0])


def fit_array(Zs):
    rows, ys = [], []
    for t in range(1, Zs.shape[0]):
        for s in range(3):
            rows.append([1, d_north[s], d_south[s], Zs[t - 1, s, 0], Zs[t - 1, s, 1]])
            ys.append(Zs[t, s])
    Xs, Ys = np.array(rows), np.array(ys)
    Bs = lstsq(Xs, Ys, rcond=None)[0]
    return Bs, Ys - Xs @ Bs


B_hat, R_hat = fit_array(Z)
year_resid = R_hat.reshape(n_years - 1, 3, 2)
cov6 = np.cov(year_resid.reshape(n_years - 1, 6).T)


def simulate_path(mode, rng_):
    if mode == "gaussian":
        errors = rng_.multivariate_normal(np.zeros(6), cov6, size=n_years - 1).reshape(n_years - 1, 3, 2)
    else:
        errors = year_resid[rng_.integers(0, n_years - 1, n_years - 1)]
    path = np.zeros_like(Z)
    path[0] = Z[0]
    for t in range(1, n_years):
        for s in range(3):
            x = np.array([1, d_north[s], d_south[s], path[t - 1, s, 0], path[t - 1, s, 1]])
            path[t, s] = x @ B_hat + errors[t - 1, s]
    return path


def count_flags(Rs, alphas):
    t2s = hotelling(Rs, Rs.mean(axis=0), np.cov(Rs.T))
    return [int((t2s > phase1_limit(len(Rs), 2, a)).sum()) for a in (alphas)]


observed = [int(frame["flag_alpha005"].sum()), int(frame["flag_alpha05"].sum())]
sim_rng = np.random.default_rng(SEED + 1)
S["null_simulation"] = {"observed_alpha005": observed[0], "observed_alpha05": observed[1], "n_sim": N_SIM}
for mode in ("gaussian", "residual_bootstrap"):
    counts = np.zeros((N_SIM, 2), dtype=int)
    for i in range(N_SIM):
        counts[i] = count_flags(fit_array(simulate_path(mode, sim_rng))[1], (ALPHA_SPC, ALPHA_TEST))
    for j, alpha in enumerate((ALPHA_SPC, ALPHA_TEST)):
        c = counts[:, j]
        S["null_simulation"][f"{mode}_alpha{alpha}"] = {
            "mean": float(c.mean()), "variance": float(c.var()), "binomial_mean": float(n_obs * alpha),
            "binomial_variance": float(n_obs * alpha * (1 - alpha)),
            "p_at_least_observed": float((c >= observed[j]).mean()),
            "binomial_p": float(stats.binomtest(observed[j], n_obs, alpha, alternative="greater").pvalue)}
pd.json_normalize(S["null_simulation"]).T.to_csv(f"{OUTDIR}/null_simulation_summary.csv", header=["value"])

with open(f"{OUTDIR}/summary_numbers.json", "w") as handle:
    json.dump(S, handle, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# figures

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
mt = S["median_trend"]
x, y_arr = national["year"].values, national["median_arrival_doy"].values
intercept = np.mean(y_arr) - mt["slope"] * np.mean(x)
x_pred = np.linspace(x.min(), x.max(), 100)
se_line = resid_sd * np.sqrt(1 / len(x) + (x_pred - x.mean()) ** 2 / sxx)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.fill_between(x_pred, intercept + mt["slope"] * x_pred - tcrit * se_line,
                intercept + mt["slope"] * x_pred + tcrit * se_line, color="#0072B2", alpha=0.15, label="95% CI")
ax.plot(x_pred, intercept + mt["slope"] * x_pred, color="#D55E00", linewidth=2.2,
        label=f"Trend: {mt['slope']:.3f} days per year (p={mt['p']:.3f})")
ax.scatter(x, y_arr, color="#0072B2", s=45, zorder=5, edgecolor="white", linewidth=0.6)
ax.set_xlabel("Year")
ax.set_ylabel("Median spring arrival date (day of year)")
ax.legend(frameon=False, loc="upper right")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig1_national_trend.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), sharey=True)
for ax, region in zip(axes, REGIONS):
    sub = region_med[region_med["region"] == region]
    fit = stats.linregress(sub["year"], sub["med"])
    ax.scatter(sub["year"], sub["med"], color=PALETTE[region], s=30, edgecolor="white", linewidth=0.5)
    xr = np.linspace(sub["year"].min(), sub["year"].max(), 50)
    ax.plot(xr, fit.intercept + fit.slope * xr, color=PALETTE[region], linewidth=2)
    mark = "*" if fit.pvalue < 0.05 else "ns"
    ax.set_title(f"{region}\nslope={fit.slope:.3f} days per year\np={fit.pvalue:.3f} ({mark})", fontsize=10.5)
    ax.set_xlabel("Year")
    sns.despine(ax=ax)
axes[0].set_ylabel("Median arrival date (day of year)")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig2_regional_trends.png", dpi=300, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for region in REGIONS:
    sub = primary_ilr[primary_ilr["region"] == region].sort_values("year")
    axes[0].plot(sub["z1"], sub["z2"], color=PALETTE[region], alpha=0.35, linewidth=1)
    sc = axes[0].scatter(sub["z1"], sub["z2"], c=sub["year"], cmap="viridis", s=40,
                         edgecolor=PALETTE[region], linewidth=1.3, label=region)
axes[0].set_xlabel("ILR coordinate 1")
axes[0].set_ylabel("ILR coordinate 2")
axes[0].legend(frameon=False, loc="lower left", fontsize=9)
plt.colorbar(sc, ax=axes[0], shrink=0.85).set_label("Year")
sns.despine(ax=axes[0])
tab["early_prop"] = tab["early"] / tab["total"]
heat = tab.pivot(index="region", columns="year", values="early_prop").reindex(["North", "Central", "South"])
sns.heatmap(heat, cmap="cividis", ax=axes[1], cbar_kws={"label": "Proportion early arrivals"}, linewidths=0.3, linecolor="white")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig3_composition_structure.png", dpi=300)
plt.close()

fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.8), sharex=True)
for ax, region in zip(axes, REGIONS):
    sub = frame[frame["region"] == region].sort_values("year")
    ax.plot(sub["year"], sub["T2"], color=PALETTE[region], linewidth=1.6, marker="o", markersize=4)
    hit = sub[sub["flag_alpha005"]]
    ax.scatter(hit["year"], hit["T2"], facecolors="none", edgecolors="black", s=90, linewidth=1.8)
    ax.axhline(ucl_spc, color="#D55E00", linestyle="--", linewidth=1.3)
    ax.axhline(ucl_test, color="grey", linestyle=":", linewidth=1.2)
    ax.set_ylabel(f"$T^2$ statistic\n({region})")
    sns.despine(ax=ax)
axes[-1].set_xlabel("Year")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig4_t2_smallmultiples.png", dpi=300)
plt.close()

fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.8), sharex=True)
for ax, region in zip(axes, REGIONS):
    sub = p2[p2["region"] == region].sort_values("year")
    ax.plot(sub["year"], sub["T2"], color=PALETTE[region], linewidth=1.6, marker="o", markersize=4)
    hit = sub[sub["flag"]]
    ax.scatter(hit["year"], hit["T2"], facecolors="none", edgecolors="black", s=90, linewidth=1.8)
    ax.axhline(ucl_p2, color="#D55E00", linestyle="--", linewidth=1.3)
    ax.set_ylabel(f"$T^2$ statistic\n({region})")
    sns.despine(ax=ax)
axes[-1].set_xlabel("Year")
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig5_phase2_monitoring.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.scatter(national["year"], national["first_arrival_doy"], color="#0072B2", s=45, edgecolor="white", linewidth=0.6, zorder=5,
           label="Annual minimum (first arrival)")
gev_year = gev[(False, "year")]
ax.plot(national["year"], -(gev_year.x[0] + gev_year.x[1] * yc), color="#D55E00", linewidth=2.2,
        label=f"GEV location trend: {-gev_year.x[1]:.3f} days per year")
q05 = quant_table.loc[quant_table["tau"] == 0.05].iloc[0]
ax.set_xlabel("Year")
ax.set_ylabel("First arrival date (day of year)")
ax.legend(frameon=False, loc="upper right")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUTDIR}/Fig6_first_arrival.png", dpi=300)
plt.close()

print(json.dumps({k: S[k] for k in ("phase1", "phase2")}, indent=1, default=str)[:3000])
