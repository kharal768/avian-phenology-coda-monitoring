"""
design_analyses.py: sampling effort, power and design analyses of the paper

Input
    The same raw TIPU export as main_analysis.py (FLYCATCHER_RAW, default
    data/raw/flycatcher_finland.txt), filtered identically, and the ILR
    coordinates written by main_analysis.py in OUTPUT_DIR.

What it does
    (1) thinning experiment on sampling effort and the expected annual minimum
    as a function of sample size; (2) variance decomposition of the annual
    median, power of the trend test and of the Phase II chart, and the number of
    years required; (3) finer latitude bands: cell sizes, zero cells and
    detectable effects; (4) geometry of the ILR transformation.

Output (directory OUTPUT_DIR, default outputs/)
    effort_thinning.csv, effort_expected_min_curve.csv, power_median_trend.csv,
    power_t2_chart.csv, finer_regions.csv, ilr_examples.csv,
    design_numbers.json, Figure 7 (ILR geometry) and Figure 3 (composition
    structure, which replaces the version written by main_analysis.py).

Run after main_analysis.py.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import statsmodels.api as sm

RAW_FILE = os.environ.get("FLYCATCHER_RAW", os.path.join("data", "raw", "flycatcher_finland.txt"))
CACHE = os.path.join(os.environ.get("OUTPUT_DIR", "outputs"), "arrival_cache.csv")
OUT = os.environ.get("OUTPUT_DIR", "outputs")
SEED = 20240607
REGIONS = ["South", "Central", "North"]
PAL = {"South": "#0072B2", "Central": "#E69F00", "North": "#009E73"}
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
R = {}


def load():
    if os.path.exists(CACHE):
        a = pd.read_csv(CACHE)
    else:
        df = pd.read_csv(RAW_FILE, sep="\t", low_memory=False, encoding="latin-1", quoting=3,
                         usecols=["countryCode", "eventDate", "lifeStage", "decimalLatitude", "decimalLongitude"])
        fi = df[df.countryCode == "FI"].copy()
        d = pd.to_datetime(fi.eventDate, errors="coerce", utc=True)
        fi["year"], fi["month"], fi["doy"] = d.dt.year, d.dt.month, d.dt.dayofyear
        a = fi[(fi.lifeStage == "adult") & (fi.month.isin([4, 5]))].dropna(subset=["decimalLatitude", "decimalLongitude"])
        a = a[(a.year >= 1990) & (a.year <= 2022)][["year", "month", "doy", "decimalLatitude", "decimalLongitude"]]
        a.to_csv(CACHE, index=False)
    a = a.copy()
    a["year"] = a.year.astype(int)
    a["region"] = np.where(a.decimalLatitude < 61.5, "South", np.where(a.decimalLatitude < 64.5, "Central", "North"))
    return a


def slope(y, x):
    x = np.asarray(x, float)
    xc = x - x.mean()
    return float((xc * (y - np.mean(y))).sum() / (xc ** 2).sum())


a = load()
years = np.sort(a.year.unique())
T = len(years)
by_year = {y: a.loc[a.year == y, "doy"].values for y in years}
n_year = np.array([len(by_year[y]) for y in years])
R["n_records"] = int(len(a))
R["records_per_year"] = dict(min=int(n_year.min()), median=float(np.median(n_year)), max=int(n_year.max()), mean=float(n_year.mean()))

# ---------------------------------------------------------------------------
# 1. Sampling effort: thinning experiment and composition versus effort
# ---------------------------------------------------------------------------
REPS = 1000
rows = []
for m in [50, 100, 200, int(n_year.min())]:
    med = np.zeros((REPS, T))
    mn = np.zeros((REPS, T))
    for k, y in enumerate(years):
        v = by_year[y]
        idx = np.argsort(rng.random((REPS, len(v))), axis=1)[:, :m]
        s = v[idx]
        med[:, k] = np.median(s, axis=1)
        mn[:, k] = s.min(axis=1)
    sl_med = np.array([slope(med[r], years) for r in range(REPS)])
    sl_min = np.array([slope(mn[r], years) for r in range(REPS)])
    rows.append(dict(records_per_year=m, mean_annual_median=med.mean(), mean_annual_minimum=mn.mean(),
                     sd_annual_median_within_year=med.std(axis=0, ddof=1).mean(),
                     sd_annual_minimum_within_year=mn.std(axis=0, ddof=1).mean(),
                     median_slope_mean=sl_med.mean(), median_slope_sd=sl_med.std(ddof=1),
                     minimum_slope_mean=sl_min.mean(), minimum_slope_sd=sl_min.std(ddof=1)))
full = dict(records_per_year="all", mean_annual_median=np.mean([np.median(by_year[y]) for y in years]),
            mean_annual_minimum=np.mean([by_year[y].min() for y in years]), sd_annual_median_within_year=np.nan,
            sd_annual_minimum_within_year=np.nan,
            median_slope_mean=slope(np.array([np.median(by_year[y]) for y in years]), years), median_slope_sd=np.nan,
            minimum_slope_mean=slope(np.array([by_year[y].min() for y in years]), years), minimum_slope_sd=np.nan)
thin = pd.DataFrame(rows + [full])
thin.to_csv(f"{OUT}/effort_thinning.csv", index=False)

# the thinning experiment at the cutoffs used for the composition: early share versus effort
q1, q2 = a.doy.quantile([1 / 3, 2 / 3]).values
a["early"] = (a.doy < q1).astype(int)
cell = a.groupby(["year", "region"]).agg(n=("doy", "size"), early=("early", "mean")).reset_index()
cell["ln_n"] = np.log(cell.n)
Xc = pd.get_dummies(cell[["ln_n", "region"]], drop_first=True).astype(float)
fit = sm.OLS(cell.early, sm.add_constant(Xc)).fit(cov_type="cluster", cov_kwds={"groups": cell.year})
R["early_share_vs_effort"] = dict(coef_per_ln_record=float(fit.params["ln_n"]), se=float(fit.bse["ln_n"]),
                                  p=float(fit.pvalues["ln_n"]), n_cells=int(len(cell)))
nat_med = np.array([np.median(by_year[y]) for y in years])
R["median_vs_records"] = dict(pearson_r=float(stats.pearsonr(n_year, nat_med)[0]), p=float(stats.pearsonr(n_year, nat_med)[1]))
R["first_vs_records_spearman"] = float(stats.spearmanr(n_year, [by_year[y].min() for y in years])[0])
# expected minimum as a function of sample size, pooled over years (centred on each year's median)
curve = []
for m in [25, 50, 100, 200, 400, 600]:
    vals = []
    for y in years:
        v = by_year[y]
        if len(v) >= m:
            s = v[np.argsort(rng.random((300, len(v))), axis=1)[:, :m]]
            vals.append((s.min(axis=1).mean() - np.median(v), np.median(s, axis=1).mean() - np.median(v)))
    vals = np.array(vals)
    curve.append(dict(m=m, years_used=len(vals), mean_min_minus_year_median=vals[:, 0].mean(), mean_median_minus_year_median=vals[:, 1].mean()))
curve = pd.DataFrame(curve)
curve.to_csv(f"{OUT}/effort_expected_min_curve.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Variance decomposition of the annual median, power and required design
# ---------------------------------------------------------------------------
B = 1000
s2 = np.array([np.var([np.median(rng.choice(by_year[y], len(by_year[y]))) for _ in range(B)], ddof=1) for y in years])
xc = years - years.mean()
b = (xc * (nat_med - nat_med.mean())).sum() / (xc ** 2).sum()
res = nat_med - nat_med.mean() - b * xc
rss_var = (res ** 2).sum() / (T - 2)
tau2 = max(rss_var - s2.mean(), 0.0)
boot_tau = []
for _ in range(2000):
    ii = rng.integers(0, T, T)
    boot_tau.append(max((res[ii] ** 2).sum() / (T - 2) - s2[ii].mean(), 0))
R["variance_decomposition"] = dict(residual_variance=float(rss_var), sampling_variance_mean=float(s2.mean()),
                                   between_year_variance=float(tau2), between_year_sd=float(np.sqrt(tau2)),
                                   between_year_sd_ci=[float(np.sqrt(np.percentile(boot_tau, 2.5))), float(np.sqrt(np.percentile(boot_tau, 97.5)))],
                                   share_between_year=float(tau2 / rss_var), mean_n=float(n_year.mean()))
s2_per_record = s2.mean() * n_year.mean()  # sampling variance of a median scales with 1/n


def power(Tn, n, beta, alpha=0.05):
    sxx = Tn * (Tn ** 2 - 1) / 12
    var = tau2 + (0 if np.isinf(n) else s2_per_record / n)
    se = np.sqrt(var / sxx)
    df = Tn - 2
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = beta / se
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


rows = []
for beta in [0.135, 0.07]:
    for n in [300, 629, 1250, 2500, np.inf]:
        req = next((Tn for Tn in range(4, 400) if power(Tn, n, beta) >= 0.8), None)
        rows.append(dict(beta_days_per_year=beta, records_per_year=("infinite" if np.isinf(n) else int(n)),
                         power_T33=power(33, n, beta), power_T50=power(50, n, beta), years_for_80pct_power=req))
pd.DataFrame(rows).to_csv(f"{OUT}/power_median_trend.csv", index=False)
sxx33 = 33 * (33 ** 2 - 1) / 12
R["mde_check"] = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * np.sqrt((tau2 + s2_per_record / n_year.mean()) / sxx33))

# power of the Phase II chart for a mean shift of delta Mahalanobis units
NS = 40000
rows = []
for nr in [45, 96, 200, np.inf]:
    for delta in [1, 2, 3, 4, 5]:
        if np.isinf(nr):
            ucl = stats.chi2.ppf(1 - 0.005, 2)
            x = rng.standard_normal((NS, 2)); x[:, 0] += delta
            pw = float(((x ** 2).sum(1) > ucl).mean())
        else:
            ucl = 2 * (nr + 1) * (nr - 1) / (nr * (nr - 2)) * stats.f.ppf(1 - 0.005, 2, nr - 2)
            hits = 0
            for _ in range(NS // 10):
                ref = rng.standard_normal((nr, 2)); mu = ref.mean(0); S = np.cov(ref.T)
                x = rng.standard_normal((10, 2)); x[:, 0] += delta
                d = x - mu
                hits += int((np.einsum("ij,jk,ik->i", d, np.linalg.inv(S), d) > ucl).sum())
            pw = hits / NS
        rows.append(dict(reference_residuals=("infinite" if np.isinf(nr) else int(nr)), shift_sd_units=delta, ucl=float(ucl),
                         power=pw, arl1=(1 / pw if pw > 0 else np.inf)))
pd.DataFrame(rows).to_csv(f"{OUT}/power_t2_chart.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Finer regions: cell sizes, zero cells, minimum detectable regional trend
# ---------------------------------------------------------------------------
def band_summary(label, band):
    d = a.assign(band=band)
    recs = []
    for bnd, g in d.groupby("band"):
        n_y = g.groupby("year").size().reindex(years, fill_value=0)
        ok = n_y >= 30
        if ok.sum() >= 20:
            yy = n_y.index[ok]
            med = np.array([np.median(g.doy[g.year == y]) for y in yy])
            xcb = yy.values - yy.values.mean()
            bb = (xcb * (med - med.mean())).sum() / (xcb ** 2).sum()
            se = np.sqrt((((med - med.mean() - bb * xcb) ** 2).sum() / (len(yy) - 2)) / (xcb ** 2).sum())
            mde = (stats.norm.ppf(.975) + stats.norm.ppf(.8)) * se
        else:
            mde = np.nan
        zero = g.assign(w=np.where(g.doy < q1, 0, np.where(g.doy < q2, 1, 2))).groupby(["year", "w"]).size().unstack(fill_value=0)
        for c in [0, 1, 2]:
            if c not in zero:
                zero[c] = 0
        recs.append(dict(band=bnd, records=len(g), cells=int(len(n_y)), empty_cells=int((n_y == 0).sum()),
                         cells_lt30=int((n_y < 30).sum()), cells_with_zero_part=int(((zero[[0, 1, 2]] == 0).any(axis=1)).sum()) + int((n_y == 0).sum()),
                         mde=mde, analysable=bool(ok.sum() >= 20)))
    t = pd.DataFrame(recs)
    nb = len(t)
    cells = t.cells.sum()
    return dict(scheme=label, bands=nb, analysable_bands=int(t.analysable.sum()),
                records_per_cell_median=float(np.median(np.concatenate([a[band == b_].groupby("year").size().reindex(years, fill_value=0).values for b_ in t.band]))),
                share_cells_lt30=float(t.cells_lt30.sum() / cells), share_cells_with_zero_part=float(t.cells_with_zero_part.sum() / cells),
                share_cells_empty=float(t.empty_cells.sum() / cells), median_mde=float(np.nanmedian(t.mde)) if t.analysable.any() else np.nan)


lat = a.decimalLatitude.values
schemes = [("Three latitude bands (this study)", a.region.values),
           ("1-degree bands", np.floor(lat).astype(int).astype(str)),
           ("0.5-degree bands", (np.floor(lat * 2) / 2).astype(str))]
pd.DataFrame([band_summary(l, b_) for l, b_ in schemes]).to_csv(f"{OUT}/finer_regions.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Geometry of the ILR transformation and the reading of the coordinate plot
# ---------------------------------------------------------------------------
def ilr_of(x):
    x = np.asarray(x, float)
    z1 = np.sqrt(2 / 3) * np.log(x[..., 0] / np.sqrt(x[..., 1] * x[..., 2]))
    z2 = np.sqrt(1 / 2) * np.log(x[..., 1] / x[..., 2])
    return z1, z2


ex = [("Equal shares", (1 / 3, 1 / 3, 1 / 3)), ("Early dominated", (0.60, 0.30, 0.10)), ("Mid dominated", (0.15, 0.70, 0.15)),
      ("Late dominated", (0.10, 0.20, 0.70)), ("Typical North cell", (0.05, 0.35, 0.60)), ("Typical South cell", (0.45, 0.40, 0.15))]
pd.DataFrame([dict(example=n, early=x[0], mid=x[1], late=x[2], z1=ilr_of(x)[0], z2=ilr_of(x)[1]) for n, x in ex]).to_csv(f"{OUT}/ilr_examples.csv", index=False)

ilr = pd.read_csv(f"{OUT}/flycatcher_ilr_coordinates_1990_2022.csv")
ilr["year"] = ilr.year.astype(int)
g = ilr.groupby("region")
R["ilr_plot"] = {}
for r in REGIONS:
    d = ilr[ilr.region == r].sort_values("year")
    pts = d[["z1", "z2"]].values
    steps = np.sqrt((np.diff(pts, axis=0) ** 2).sum(1)).mean()
    perm = []
    for _ in range(2000):
        pp = pts[rng.permutation(len(pts))]
        perm.append(np.sqrt((np.diff(pp, axis=0) ** 2).sum(1)).mean())
    rho = stats.spearmanr(d.year, d.z1)
    R["ilr_plot"][r] = dict(mean_z1=float(d.z1.mean()), mean_z2=float(d.z2.mean()), sd_z1=float(d.z1.std()), sd_z2=float(d.z2.std()),
                            mean_step=float(steps), mean_step_permuted=float(np.mean(perm)),
                            p_step=float((np.sum(np.array(perm) <= steps) + 1) / (len(perm) + 1)),
                            spearman_year_z1=float(rho[0]), p_year_z1=float(rho[1]))
grand = ilr.z1.mean()
ss_b = sum(len(ilr[ilr.region == r]) * (ilr[ilr.region == r].z1.mean() - grand) ** 2 for r in REGIONS)
R["ilr_plot"]["eta2_region_z1"] = float(ss_b / ((ilr.z1 - grand) ** 2).sum())
grand2 = ilr.z2.mean()
R["ilr_plot"]["eta2_region_z2"] = float(sum(len(ilr[ilr.region == r]) * (ilr[ilr.region == r].z2.mean() - grand2) ** 2 for r in REGIONS) / ((ilr.z2 - grand2) ** 2).sum())

# Figure 7: geometry of the transformation
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
g1 = np.linspace(-4.2, 4.2, 400)
G1, G2 = np.meshgrid(g1, np.linspace(-3.2, 3.2, 400))
# inverse ILR for D=3
clr1 = np.sqrt(2 / 3) * G1
clr2 = -G1 / np.sqrt(6) + G2 / np.sqrt(2)
clr3 = -G1 / np.sqrt(6) - G2 / np.sqrt(2)
den = np.exp(clr1) + np.exp(clr2) + np.exp(clr3)
P = [np.exp(clr1) / den, np.exp(clr2) / den, np.exp(clr3) / den]
cs = ax[0].contour(G1, G2, P[0], levels=[0.05, 0.1, 0.2, 1 / 3, 0.5, 0.7, 0.9], colors="#444444", linewidths=0.8)
ax[0].clabel(cs, fmt=lambda v: f"early {v:.2f}", fontsize=9)
ax[0].contour(G1, G2, G2, levels=[0], colors="#999999", linestyles=":", linewidths=0.8)
ax[0].plot(0, 0, "k+", ms=9)
ax[0].text(0.05, 0.12, "equal shares", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
ax[0].text(3.55, 1.4, "early\ndominated", fontsize=9.5, ha="center", color="#444444")
ax[0].text(-3.6, 2.7, "mid dominated", fontsize=9.5, color="#444444")
ax[0].text(-3.6, -2.9, "late dominated", fontsize=9.5, color="#444444")
ax[0].set_xlabel(r"$z_1=\sqrt{2/3}\,\ln\!\left(x_{\rm early}/\sqrt{x_{\rm mid}x_{\rm late}}\right)$")
ax[0].set_ylabel(r"$z_2=\sqrt{1/2}\,\ln\!\left(x_{\rm mid}/x_{\rm late}\right)$")
ax[0].set_xlim(-4.2, 4.2); ax[0].set_ylim(-3.2, 3.2)
ax[0].set_title("Lines of constant early share in the ILR plane", fontsize=10)
# right panel: effect of the sample size on one observation: lattice of count compositions n=20 and n=100
for nn, col, mk in [(20, "#D55E00", "o"), (100, "#0072B2", ".")]:
    pts = []
    for i in range(nn + 1):
        for j in range(nn + 1 - i):
            k = nn - i - j
            c = np.array([i, j, k], float)
            if (c == 0).any():
                c = c + 0.5
            c = c / c.sum()
            pts.append(ilr_of(c))
    pts = np.array(pts)
    ax[1].scatter(pts[:, 0], pts[:, 1], s=8 if nn == 20 else 3, c=col, marker=mk, alpha=0.7, label=f"all outcomes for n={nn} captures")
ax[1].set_xlabel(r"$z_1$"); ax[1].set_ylabel(r"$z_2$")
ax[1].set_title("Reachable compositions for small samples\n(zero cells shifted by 0.5)", fontsize=10)
ax[1].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, markerscale=3, handletextpad=0.3, columnspacing=1.5)
fig.tight_layout()
fig.savefig(f"{OUT}/Fig7_ilr_geometry.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 3: coordinate plot with regional centroids and ellipses, heat map with integer years
comp = pd.read_csv(f"{OUT}/flycatcher_regional_composition_1990_2022.csv")
comp["year"] = comp.year.astype(int)
fig = plt.figure(figsize=(12, 4.8))
ax1 = fig.add_axes([0.06, 0.15, 0.36, 0.78])
sc = None
for r in REGIONS:
    d = ilr[ilr.region == r].sort_values("year")
    ax1.plot(d.z1, d.z2, color=PAL[r], lw=0.6, alpha=0.45)
    sc = ax1.scatter(d.z1, d.z2, c=d.year, cmap="viridis", s=22, edgecolor=PAL[r], linewidth=1.3, zorder=3, vmin=1990, vmax=2022)
    m1, m2 = d.z1.mean(), d.z2.mean()
    cov = np.cov(d[["z1", "z2"]].values.T)
    w, v = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax1.add_patch(Ellipse((m1, m2), 2 * 1.5 * np.sqrt(w[1]), 2 * 1.5 * np.sqrt(w[0]), angle=ang, fill=False, ec=PAL[r], lw=1.6, ls="--"))
    ax1.plot(m1, m2, marker="X", color=PAL[r], ms=11, mec="white", mew=1.2, zorder=4)
from matplotlib.lines import Line2D
ax1.legend(handles=[Line2D([], [], color=PAL[r], marker="X", ms=8, mec="white", ls="--", lw=1.4, label=r) for r in REGIONS],
           loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)
ax1.set_xlabel("ILR coordinate 1 (early share against mid and late)")
ax1.set_ylabel("ILR coordinate 2 (mid against late)")
cb = fig.colorbar(sc, cax=fig.add_axes([0.435, 0.15, 0.012, 0.78])); cb.set_label("Year")
ax2 = fig.add_axes([0.58, 0.15, 0.31, 0.78])
piv = comp.pivot(index="region", columns="year", values="early").div(comp.pivot(index="region", columns="year", values="total")).loc[["North", "Central", "South"]]
im = ax2.imshow(piv.values, aspect="auto", cmap="cividis", vmin=0, vmax=0.75)
ax2.set_yticks(range(3)); ax2.set_yticklabels(piv.index)
ticks = list(range(0, len(piv.columns), 4))
ax2.set_xticks(ticks); ax2.set_xticklabels([str(piv.columns[i]) for i in ticks], rotation=90)
ax2.set_xlabel("Year")
cb2 = fig.colorbar(im, cax=fig.add_axes([0.905, 0.15, 0.012, 0.78])); cb2.set_label("Proportion early arrivals")
fig.savefig(f"{OUT}/Fig3_composition_structure.png", dpi=300)
plt.close(fig)

json.dump(R, open(f"{OUT}/design_numbers.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
