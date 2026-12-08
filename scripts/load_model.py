"""Research Question 2: how sensitive is daily peak load to temperature and humidity?

Each step is explained in comments next to the code that does it. Output columns are
defined in results/README.md.

What it does:
  1. Loads daily peak load and weather for 2015-2025, leaving out outage and COVID days.
  2. For each zone, grid-searches the balance points and fits five models:
     M1 temperature | M2 + humidity | M3 heat index | M4 curved cooling | M5 curved + humidity.
  3. Reports cooling and heating sensitivity (MW per deg C) with 95% confidence intervals.
  4. Tests every model out of sample (train 2015-2021, test 2022-2025).
  5. Refits M1 in rolling 5-year windows to see whether sensitivity is changing.

Inputs  (data/processed/, from build_zone_daily.py): zone_daily.parquet, zone_hourly.parquet
Outputs:
    results/load_model_coefficients.csv     full-sample (2015-2025) fits with 95% CIs
    results/load_model_validation.csv       out-of-sample accuracy, train 2015-2021 / test 2022-2025
    results/load_sensitivity_over_time.csv  M1 cooling sensitivity in rolling 5-year windows
    figures/load_vs_temperature.png         daily peak vs. temperature with fitted M1 and M4 curves
    figures/model_comparison.png            out-of-sample error of M1-M5
    figures/sensitivity_over_time.png       rolling-window cooling sensitivity

Run from the repository root:
    python scripts/load_model.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Input/output folders.
PROCESSED = Path("data/processed")
RESULTS = Path("results")
FIGURES = Path("figures")
LOCAL_TZ = "America/New_York"

# The three study zones and their figure colors.
ZONES = {"J": "NYC (LaGuardia)", "K": "Long Island (Islip)", "C": "Central (Syracuse)"}
ZONE_COLORS = {"J": "#2a78d6", "K": "#eb6834", "C": "#1baf7a"}   # same as climate_trends.png
# Years used to fit the main models, and the train/test split for the out-of-sample test.
FIT_YEARS = (2015, 2025)
TRAIN_YEARS = (2015, 2021)
TEST_YEARS = (2022, 2025)
# Candidate thresholds tried by the grid search in select_balance_points(), deg C.
# np.arange(14, 24.01, 0.5) = 14, 14.5, ..., 24 (the .01 makes sure 24 is included).
# TC = cooling balance point, TH = heating balance point, TD0 = dewpoint threshold (M2, M5),
# TC_HI = cooling balance point on the heat-index scale (M3).
TC_GRID = np.arange(14, 24.01, 0.5)
TH_GRID = np.arange(6, 18.01, 0.5)
TD0_GRID = np.arange(8, 24.01, 1.0)   # widened after first test: K hit the 20 C edge
TC_HI_GRID = np.arange(14, 26.01, 0.5)
# Newey-West lag (days) for standard errors, and the rolling-window length (years).
HAC_LAGS = 7
WINDOW_YEARS = 5


# ---------------------------------------------------------------- data
def load_data() -> pd.DataFrame:
    """Load the daily zone table and keep the days used for modeling."""
    d = pd.read_parquet(PROCESSED / "zone_daily.parquet")
    # Daily mean heat index (used by M3): average the hourly heat index over each local
    # calendar day. A day needs at least 18 valid hours, otherwise it is left blank.
    h = pd.read_parquet(PROCESSED / "zone_hourly.parquet", columns=["time_utc", "zone", "heat_index_c"])
    h["date"] = h["time_utc"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None).dt.normalize()
    hi = h.groupby(["zone", "date"])["heat_index_c"].agg(["mean", "count"]).reset_index()
    hi.loc[hi["count"] < 18, "mean"] = np.nan
    hi = hi.rename(columns={"mean": "hi_mean_c"}).drop(columns="count")
    # Attach it to the daily table, plus yesterday's value.
    d = d.merge(hi, on=["zone", "date"], how="left").sort_values(["zone", "date"])
    d["hi_mean_lag1_c"] = d.groupby("zone")["hi_mean_c"].shift(1)   # zone_daily has no date gaps
    # Time trend in years since 2015 (e.g. July 1, 2020 is about 5.5). It absorbs slow
    # changes in load unrelated to weather (efficiency, rooftop solar, economy).
    d["trend"] = d["year"] - 2015 + (d["date"].dt.day_of_year - 1) / 365.25
    # Keep days with complete data that are not flagged as a major outage (2003 blackout,
    # Irene, Sandy) and not in the spring-2020 COVID lockdown.
    need = ["peak_mw", "tmean_c", "tmean_lag1_c", "dewpoint_mean_c", "hi_mean_c", "hi_mean_lag1_c"]
    keep = d[need].notna().all(axis=1) & ~d["exclude"] & ~d["covid_lockdown"]
    return d[keep].reset_index(drop=True)


def calendar_matrix(d: pd.DataFrame) -> pd.DataFrame:
    """Calendar predictors: month and weekday dummies, holiday flag, and time trend."""
    # Dummies are 0/1 columns (e.g. m_7 = 1 on July days). drop_first leaves out January
    # and Monday as the baseline, so each coefficient means 'MW above a January Monday'.
    month = pd.get_dummies(d["month"].astype(int), prefix="m", drop_first=True, dtype=float)
    dow = pd.get_dummies(d["dow"].astype(int), prefix="dow", drop_first=True, dtype=float)
    # Always create every column, even if a month or weekday is missing from this sample.
    month = month.reindex(columns=[f"m_{i}" for i in range(2, 13)], fill_value=0.0)
    dow = dow.reindex(columns=[f"dow_{i}" for i in range(1, 7)], fill_value=0.0)
    cal = pd.concat([month, dow], axis=1)
    cal["holiday"] = d["is_holiday"].astype(float).values
    cal["trend"] = d["trend"].values
    return cal


def weather_matrix(d: pd.DataFrame, model: str, tc: float, th: float, td0: float | None) -> pd.DataFrame:
    """Weather predictors for one model, given its balance points tc, th and dewpoint threshold td0."""
    # T = daily mean temperature, today and yesterday.
    # The five models: M1 temperature only | M2 + humidity | M3 heat index on the cooling side
    # | M4 curved cooling | M5 curved cooling + humidity.
    t, t_lag = d["tmean_c"], d["tmean_lag1_c"]
    # The cooling side uses T, except M3, which uses the daily mean heat index instead.
    c, c_lag = (d["hi_mean_c"], d["hi_mean_lag1_c"]) if model == "M3" else (t, t_lag)
    # Every model has these three 'hinge' terms. clip(lower=0) turns (T - tc) into
    # max(0, T - tc): zero below the balance point, then rising 1 per deg C above it.
    #   cooling_today     = max(0, T - tc)
    #   cooling_yesterday = max(0, T_yesterday - tc)  (heat stored in buildings during heat waves)
    #   heating           = max(0, th - T)
    w = pd.DataFrame({"cooling_today": (c - tc).clip(lower=0), "cooling_yesterday": (c_lag - tc).clip(lower=0),
                      "heating": (th - t).clip(lower=0)})
    # M4 and M5 add cooling_today squared, so load can rise faster and faster on the hottest days
    # (added because M1 under-predicted NYC's hottest test days by about 800 MW).
    if model in ("M4", "M5"):
        w["cooling_squared"] = w["cooling_today"] ** 2
    # M2 and M5 add humidity: dewpoint above td0, counted only on cooling days (T > tc).
    # (t > tc) is True/False, which multiplies as 1/0.
    if model in ("M2", "M5"):
        w["humidity"] = (d["dewpoint_mean_c"] - td0).clip(lower=0) * (t > tc)
    return w


def design(d, model, tc, th, td0=None) -> pd.DataFrame:
    """Full predictor table ('design matrix') for a regression, one row per day."""
    # The model for each day d:
    #   peak_d = a + (weather terms above) + month + weekday + holiday + trend + error
    X = pd.concat([weather_matrix(d, model, tc, th, td0).reset_index(drop=True),
                   calendar_matrix(d).reset_index(drop=True)], axis=1)
    # Column of 1s = the intercept 'a'.
    X.insert(0, "const", 1.0)
    return X


# ---------------------------------------------------------------- fitting
def rmse_of(d, model, tc, th, td0=None) -> float:
    """Error (RMSE, MW) of a quick least-squares fit; used only by the grid search."""
    X = design(d, model, tc, th, td0).to_numpy()
    y = d["peak_mw"].to_numpy()
    # Plain least squares with numpy: much faster than statsmodels, which matters because the
    # grid search fits hundreds of models, and standard errors aren't needed to compare them.
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sqrt(np.mean((y - X @ beta) ** 2)))


def select_balance_points(d: pd.DataFrame) -> dict:
    """Grid-search the balance points on the given data only; returns (tc, th, td0) for each model."""
    # M1: try every (tc, th) pair on the grids with th <= tc and keep the lowest-error pair.
    best = min(((rmse_of(d, "M1", tc, th), tc, th) for tc in TC_GRID for th in TH_GRID if th <= tc))
    _, tc, th = best
    # M2: keep M1's tc and th, and try every dewpoint threshold.
    td0 = min((rmse_of(d, "M2", tc, th, td0), td0) for td0 in TD0_GRID)[1]
    # M3: keep th, and search its own cooling balance point on the heat-index scale.
    tc_hi = min((rmse_of(d, "M3", c, th), c) for c in TC_HI_GRID if c >= th)[1]
    # M4 reuses M1's balance points and M5 reuses M2's. None = no dewpoint threshold.
    return {"M1": (tc, th, None), "M2": (tc, th, td0), "M3": (tc_hi, th, None),
            "M4": (tc, th, None), "M5": (tc, th, td0)}


def fit(d, model, params):
    """Fit one model; returns (results, predictor names in coefficient order)."""
    tc, th, td0 = params
    X = design(d, model, tc, th, td0)
    # Ordinary least squares with Newey-West (HAC) standard errors. Errors on nearby days are
    # correlated (heat waves last several days), which would make ordinary standard errors
    # too small; maxlags=7 allows for correlation up to a week apart.
    return sm.OLS(d["peak_mw"].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS}), X.columns


def sustained(res, names, denom, t_ref=None, tc=None):
    """Sustained cooling sensitivity (MW per deg C) with its 95% CI, also as % of denom."""
    names = list(names)
    # 'Sustained' = today AND yesterday both 1 C warmer, so the two cooling coefficients are
    # added. g marks which coefficients to add up (1 = include, 0 = leave out).
    g = np.zeros(len(names))
    g[names.index("cooling_today")] = 1.0
    g[names.index("cooling_yesterday")] = 1.0
    # Curved models (M4, M5): the slope of b*x^2 is 2*b*x, so it depends on temperature.
    # It is evaluated at t_ref, where x = t_ref - tc.
    if "cooling_squared" in names and t_ref is not None:
        g[names.index("cooling_squared")] = 2 * max(0.0, t_ref - tc)
    params, cov = np.asarray(res.params), np.asarray(res.cov_params())
    # Estimate = sum of the chosen coefficients. Its variance is g' Cov g, which accounts
    # for the coefficients being correlated. 95% CI = estimate +/- 1.96 standard errors.
    # The last two values express the estimate and CI half-width as % of denom.
    est = float(g @ params)
    se = float(np.sqrt(g @ cov @ g))
    return est, est - 1.96 * se, est + 1.96 * se, 100 * est / denom, 100 * 1.96 * se / denom


# ---------------------------------------------------------------- analyses
def coefficients(data) -> pd.DataFrame:
    """Fit all five models for each zone on 2015-2025 and build the coefficients table."""
    rows = []
    for zone in ZONES:
        d = data[(data["zone"] == zone) & data["year"].between(*FIT_YEARS)].reset_index(drop=True)
        # Balance points for this zone, then summer/winter reference values used to express
        # sensitivities as % of peak and to define a 'typical' and a 'hot' summer day.
        bp = select_balance_points(d)
        summer_peak = d.loc[d["month"].isin([6, 7, 8]), "peak_mw"].mean()
        winter_peak = d.loc[d["month"].isin([12, 1, 2]), "peak_mw"].mean()
        jja_t = d.loc[d["month"].isin([6, 7, 8]), "tmean_c"]
        t_mean, t_hot = float(jja_t.mean()), float(jja_t.quantile(0.95))
        # Fit each model and compute its sensitivities at the mean and the hot-day temperature.
        for model, params in bp.items():
            res, names = fit(d, model, params)
            est, lo, hi, pct, pct_ci = sustained(res, names, summer_peak, t_mean, params[0])
            h_est, h_lo, h_hi, h_pct, _ = sustained(res, names, summer_peak, t_hot, params[0])
            # Heating sensitivity is a single coefficient: MW per deg C colder, below th.
            k = list(names).index("heating")
            # One output row per zone and model (columns defined in results/README.md).
            row = {"zone": zone, "zone_name": ZONES[zone], "model": model, "n_days": len(d),
                   "cooling_balance_point_c": params[0], "heating_balance_point_c": params[1], "humidity_dewpoint_threshold_c": params[2],
                   "cooling_sensitivity_mw_per_c": round(est, 1), "cooling_sensitivity_ci95_low": round(lo, 1), "cooling_sensitivity_ci95_high": round(hi, 1),
                   "cooling_sensitivity_pct_of_summer_peak": round(pct, 2),
                   "cooling_sensitivity_pct_ci95_halfwidth": round(pct_ci, 2),
                   "summer_mean_daily_temp_c": round(t_mean, 1), "hot_day_temp_c_95th_percentile": round(t_hot, 1),
                   "hot_day_cooling_sensitivity_mw_per_c": round(h_est, 1), "hot_day_cooling_sensitivity_ci95_low": round(h_lo, 1),
                   "hot_day_cooling_sensitivity_ci95_high": round(h_hi, 1), "hot_day_cooling_sensitivity_pct_of_summer_peak": round(h_pct, 2),
                   "heating_sensitivity_mw_per_c": round(np.asarray(res.params)[k], 1),
                   "heating_sensitivity_pct_of_winter_peak": round(100 * np.asarray(res.params)[k] / winter_peak, 2),
                   "mean_summer_daily_peak_mw": round(summer_peak, 0), "r_squared": round(res.rsquared, 3)}
            # Extra columns for the models that have them: curvature (M4, M5) and humidity (M2, M5).
            if model in ("M4", "M5"):
                q = list(names).index("cooling_squared")
                row["cooling_curvature_mw_per_c2"] = round(np.asarray(res.params)[q], 2)
                row["cooling_curvature_p_value"] = round(np.asarray(res.pvalues)[q], 4)
            if model in ("M2", "M5"):
                m = list(names).index("humidity")
                row["humidity_effect_mw_per_c_dewpoint"] = round(np.asarray(res.params)[m], 1)
                row["humidity_effect_p_value"] = round(np.asarray(res.pvalues)[m], 4)
            rows.append(row)
    return pd.DataFrame(rows)


def validation(data) -> pd.DataFrame:
    """Out-of-sample test: fit on 2015-2021, predict 2022-2025, and measure the error."""
    rows = []
    for zone in ZONES:
        z = data[data["zone"] == zone]
        train = z[z["year"].between(*TRAIN_YEARS)].reset_index(drop=True)
        test = z[z["year"].between(*TEST_YEARS)].reset_index(drop=True)
        # Balance points come from the training years only, so the test years stay unseen.
        bp = select_balance_points(train)
        # 'Top' days = the 5% of test days with the highest actual load.
        top = test["peak_mw"] >= test["peak_mw"].quantile(0.95)
        for model, (tc, th, td0) in bp.items():
            Xtr = design(train, model, tc, th, td0)
            # Plain OLS is enough here: only predictions are needed, not standard errors.
            res = sm.OLS(train["peak_mw"].to_numpy(), Xtr).fit()
            pred = res.predict(design(test, model, tc, th, td0)[Xtr.columns])
            # err = actual - predicted, so positive errors mean the model predicted too low.
            err = test["peak_mw"].to_numpy() - pred.to_numpy()
            mean_load = test["peak_mw"].mean()
            rows.append({"zone": zone, "model": model, "n_test_days": len(test),
                         "test_rmse_mw": round(np.sqrt(np.mean(err ** 2)), 1),
                         "test_rmse_pct_of_mean_peak": round(100 * np.sqrt(np.mean(err ** 2)) / mean_load, 2),
                         "test_mape_pct": round(100 * np.mean(np.abs(err) / test["peak_mw"].to_numpy()), 2),
                         "test_top5pct_days_rmse_mw": round(np.sqrt(np.mean(err[top] ** 2)), 1),
                         "test_top5pct_days_bias_mw": round(np.mean(err[top]), 1),
                         "cooling_balance_point_c": tc, "heating_balance_point_c": th, "humidity_dewpoint_threshold_c": td0})
    return pd.DataFrame(rows)


def sensitivity_over_time(data, coef) -> pd.DataFrame:
    """Refit M1 in rolling 5-year windows to see whether cooling sensitivity has changed."""
    rows = []
    for zone in ZONES:
        z = data[data["zone"] == zone]
        c = coef[(coef["zone"] == zone) & (coef["model"] == "M1")].iloc[0]
        params = (c["cooling_balance_point_c"], c["heating_balance_point_c"], None)
        # First year with at least 300 usable days (J and K start in 2005).
        first = int(z.groupby("year").size().loc[lambda s: s >= 300].index.min())
        # Windows 2005-2009, 2006-2010, ..., 2021-2025. Balance points are held at the
        # full-sample M1 values, so only the slopes can change between windows.
        for start in range(first, FIT_YEARS[1] - WINDOW_YEARS + 2):
            w = z[z["year"].between(start, start + WINDOW_YEARS - 1)].reset_index(drop=True)
            res, names = fit(w, "M1", params)
            summer_peak = w.loc[w["month"].isin([6, 7, 8]), "peak_mw"].mean()
            est, lo, hi, pct, pct_ci = sustained(res, names, summer_peak)
            rows.append({"zone": zone, "window": f"{start}-{start + WINDOW_YEARS - 1}",
                         "center_year": start + WINDOW_YEARS // 2, "n_days": len(w),
                         # The window's average June-August daily peak: the denominator of the % column,
                         # so readers can see whether a % change comes from MW/C or from the baseline.
                         "mean_summer_daily_peak_mw": round(summer_peak, 0),
                         "cooling_sensitivity_mw_per_c": round(est, 1), "cooling_sensitivity_ci95_low": round(lo, 1),
                         "cooling_sensitivity_ci95_high": round(hi, 1), "cooling_sensitivity_pct_of_summer_peak": round(pct, 2),
                         "cooling_sensitivity_pct_ci95_halfwidth": round(pct_ci, 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def style(ax):
    """Shared plot styling: light horizontal gridlines, no top/right borders, gray axes."""
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9994")
    ax.tick_params(colors="#52514e", labelsize=8)


def fig_load_vs_temperature(data, coef, out):
    """Figure: daily peak load vs temperature for each zone, with the fitted M1 and M4 curves."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, zone in zip(axes, ZONES):
        d = data[(data["zone"] == zone) & data["year"].between(*FIT_YEARS)].reset_index(drop=True)
        c = coef[(coef["zone"] == zone) & (coef["model"] == "M1")].iloc[0]
        params = (c["cooling_balance_point_c"], c["heating_balance_point_c"], None)
        ax.scatter(d["tmean_c"], d["peak_mw"], s=4, color=ZONE_COLORS[zone], alpha=0.25, lw=0,
                   label="One day (2015-2025)")
        # Fitted curve ('partial dependence'): for each temperature T on the grid, pretend every
        # day had today's and yesterday's temperature = T, predict, and average. This shows the
        # temperature effect with month, weekday and trend effects averaged out.
        grid = np.linspace(d["tmean_c"].quantile(0.002), d["tmean_c"].quantile(0.998), 80)
        for model, color, ls, label in (("M1", "#0b0b0b", "-", "M1: straight cooling line"),
                                        ("M4", "#6250d6", "--", "M4: curved cooling")):
            res, names = fit(d, model, params)
            curve = []
            for t in grid:
                dd = d.copy()
                dd["tmean_c"] = t
                dd["tmean_lag1_c"] = t
                curve.append(res.predict(design(dd, model, *params)[names]).mean())
            ax.plot(grid, curve, color=color, lw=2, ls=ls, label=label)
        for x in params[:2]:
            ax.axvline(x, color="#9a9994", lw=1, ls=":",
                       label="Balance points (heating Th, cooling Tc)" if x == params[0] else None)
        ax.set_title(f"Zone {zone}: {ZONES[zone]}", loc="left", fontsize=10)
        ax.set_xlabel("Daily mean temperature (°C)", fontsize=9, color="#52514e")
        # Each zone has its own load scale, so every panel gets its own y label.
        ax.set_ylabel("Daily peak load (MW)", fontsize=9, color="#52514e")
        style(ax)
    # One shared legend above the panels so it doesn't cover the balance-point lines.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               fontsize=8, markerscale=3)
    fig.text(0.5, 0.005, "Points: one per day, daily peak load vs. daily mean temperature (local calendar days, "
             "2015-2025; outages and COVID lockdown excluded). Lines: model fits with calendar effects averaged out. "
             "Sources: NYISO, NOAA GHCNh.", ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_model_comparison(val, out):
    """Figure: out-of-sample error of M1-M5 for each zone, all days and top-5% days."""
    shades = {"M1": "#0b0b0b", "M2": "#52514e", "M3": "#9a9994", "M4": "#6250d6", "M5": "#6250d6"}
    markers = {"M1": "o", "M2": "s", "M3": "^", "M4": "D", "M5": "P"}
    models = list(shades)
    names = {"M1": "M1: temperature only", "M2": "M2: + dewpoint", "M3": "M3: heat index",
             "M4": "M4: curved cooling", "M5": "M5: curved + dewpoint"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, col, title, xlabel in zip(axes, ["test_rmse_pct_of_mean_peak", "test_top5pct_days_rmse_mw"],
                                      ["All test days", "5% highest-load test days"],
                                      ["RMSE, % of mean daily peak", "RMSE (MW)"]):
        for i, zone in enumerate(ZONES):
            for k, model in enumerate(models):
                v = val[(val["zone"] == zone) & (val["model"] == model)][col].iloc[0]
                ax.scatter(v, i + (k - 2) * 0.14, color=shades[model], marker=markers[model], s=45,
                           label=names[model] if i == 0 else None, zorder=3)
        ax.set_yticks(range(len(ZONES)), [f"Zone {z}\n{ZONES[z].split(' (')[0]}" for z in ZONES])
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9, color="#52514e")
        style(ax)
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("NYISO load zone", fontsize=9, color="#52514e")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5),
                   title="Model", title_fontsize=8)
    fig.text(0.5, 0.01, "Each marker: one model's prediction error for 2022-2025 after fitting on 2015-2021 "
             "(lower is better).",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_sensitivity(sens, out):
    """Figure: rolling 5-year cooling sensitivity (% of summer peak per deg C) with 95% CI."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for zone in ZONES:
        s = sens[sens["zone"] == zone]
        ax.fill_between(s["center_year"], s["cooling_sensitivity_pct_of_summer_peak"] - s["cooling_sensitivity_pct_ci95_halfwidth"],
                        s["cooling_sensitivity_pct_of_summer_peak"] + s["cooling_sensitivity_pct_ci95_halfwidth"],
                        color=ZONE_COLORS[zone], alpha=0.15, lw=0)
        ax.plot(s["center_year"], s["cooling_sensitivity_pct_of_summer_peak"], color=ZONE_COLORS[zone], lw=2,
                marker="o", ms=4, label=f"Zone {zone}: {ZONES[zone]}")
    ax.set_title("Cooling sensitivity of daily peak load, rolling 5-year windows (model M1)",
                 loc="left", fontsize=10)
    ax.set_xlabel("Center year of 5-year window", fontsize=9, color="#52514e")
    ax.set_ylabel("% of mean summer daily peak per °C", fontsize=9, color="#52514e")
    ax.set_xticks(range(2004, 2025, 2))
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color="#9a9994", alpha=0.3, lw=0))
    labels.append("Shading: 95% CI (Newey-West)")
    ax.legend(handles, labels, frameon=False, fontsize=8)
    style(ax)
    fig.text(0.5, 0.005, "Each point: M1 refit on one 5-year window, plotted at its center year; balance points "
             "held at their 2015-2025 values.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Run the whole RQ2 analysis: fit, validate, rolling windows, save tables and figures."""
    # Step 1: load and filter the daily data.
    data = load_data()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    # Step 2: fit the models (2015-2025), test them out of sample, and run rolling windows.
    coef = coefficients(data)
    val = validation(data)
    sens = sensitivity_over_time(data, coef)
    # Step 3: save the three tables and three figures.
    coef.to_csv(RESULTS / "load_model_coefficients.csv", index=False)
    val.to_csv(RESULTS / "load_model_validation.csv", index=False)
    sens.to_csv(RESULTS / "load_sensitivity_over_time.csv", index=False)
    fig_load_vs_temperature(data, coef, FIGURES / "load_vs_temperature.png")
    fig_model_comparison(val, FIGURES / "model_comparison.png")
    fig_sensitivity(sens, FIGURES / "sensitivity_over_time.png")

    # Step 4: print the key numbers.
    pd.set_option("display.width", 200)
    print("Full-sample fits (2015-2025):")
    print(coef[["zone", "model", "cooling_balance_point_c", "heating_balance_point_c", "humidity_dewpoint_threshold_c",
                "cooling_sensitivity_mw_per_c", "hot_day_cooling_sensitivity_mw_per_c",
                "cooling_sensitivity_pct_of_summer_peak", "hot_day_cooling_sensitivity_pct_of_summer_peak",
                "r_squared"]].to_string(index=False))
    print("\nOut-of-sample (train 2015-2021, test 2022-2025):")
    print(val[["zone", "model", "test_rmse_mw", "test_rmse_pct_of_mean_peak", "test_mape_pct", "test_top5pct_days_rmse_mw", "test_top5pct_days_bias_mw"]]
          .to_string(index=False))
    print(f"\nSaved results/ (3 tables) and figures/ (3 figures)")


# Runs main() only when this file is run directly. When projections.py or
# mesonet_comparison.py import this file, main() does NOT run; they call the functions.
if __name__ == "__main__":
    main()
