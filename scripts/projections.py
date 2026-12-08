"""Research Question 3: how much would peak load rise under +1, +2, +3 C of warming?

"Delta method": take each zone's real daily weather from past years, warm every day by
dT, and run it through the load models fitted in load_model.py, with today's grid held fixed.
Each step is explained in comments next to the code that does it.

What it does:
  1. Fits M5 (central estimate) and M1 (conservative) for each zone exactly as in load_model.py.
  2. Warms every day of past weather by 0, 1, 2 and 3 deg C at constant relative humidity and
     predicts daily peak load with today's grid.
  3. Summarizes typical and 1-in-10-year annual peaks, winter peaks, and days per year above
     today's 1-in-10-year peak.
  4. Repeats with 1,000 draws of the model coefficients to get 95% ranges.
  5. For each past year, how much higher that year's summer peak would have been if it had
     been 1 deg C warmer (MW per deg C, year by year).

Inputs:  data/processed/zone_daily.parquet (+ zone_hourly.parquet via load_model.load_data)
Outputs:
    results/projections_summary.csv   per zone, model, and warming level
    results/summer_peak_per_c.csv     per zone, model, and year: summer peak increase per 1 deg C
    figures/projected_peaks.png       % change in the 1-in-10-year peak vs. warming
    figures/peak_frequency.png        days per year above today's 1-in-10-year peak
    figures/summer_peak_per_c.png     each year's summer peak increase per 1 deg C

Run from the repository root (reuses functions from scripts/load_model.py):
    python scripts/projections.py

Caveats: uniform warming (heat waves may warm more); today's technology (no air-conditioning
growth or building/vehicle electrification, so the projected WINTER decrease does not reflect
New York's electrified future); +3 C extrapolates beyond the hottest observed days.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Let Python find load_model.py (same folder) and import it as L, so the projections
# use exactly the same model code. Importing does not run load_model's main().
sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_model as L  # noqa: E402

RESULTS = Path("results")
FIGURES = Path("figures")
# Settings: warming levels (deg C), models to run (M5 = central, M1 = conservative),
# number of random coefficient draws for uncertainty, and a fixed random seed so the
# results are identical every run.
WARMING = [0.0, 1.0, 2.0, 3.0]
MODELS = ["M5", "M1"]
N_DRAWS = 1000
SEED = 2026
# Historical weather years used as the 'base climate' for each zone.
WEATHER_YEARS = {"J": (2005, 2025), "K": (2005, 2025), "C": (2002, 2025)}
# Time trend fixed at mid-2025 ('today's grid'), so only the weather changes.
TREND_2025 = 2025 - 2015 + 0.5
# Supply-side context (illustrative only): substation power transformers lose about 0.38% of
# their capacity per 1 F above their reference temperature = 0.68% per 1 C (Meier et al. 2024,
# NYS Climate Impacts Assessment Ch. 6, section 3.2.1.1). This rate is for transformers, not
# transmission lines; the chapter gives no per-degree rate for lines.
TRANSFORMER_PCT_PER_C = -0.38 * 1.8   # Meier et al. (2024): -0.38% per 1 F


def warm_dewpoint(t, td, dt):
    """New dewpoint after warming t by dt with relative humidity held constant (Magnus)."""
    a, b = 17.625, 243.04
    # Keep RH fixed: find the dewpoint whose saturation ratio at the new temperature (t + dt)
    # matches today's ratio at t. Warmer air at the same RH holds more moisture.
    gamma = a * td / (b + td) - a * t / (b + t) + a * (t + dt) / (b + t + dt)
    return b * gamma / (a - gamma)


def base_weather(zone: str) -> pd.DataFrame:
    """The historical daily weather for one zone that gets warmed in each scenario."""
    d = pd.read_parquet(L.PROCESSED / "zone_daily.parquet")
    y0, y1 = WEATHER_YEARS[zone]
    d = d[(d["zone"] == zone) & d["year"].between(y0, y1)]
    # Every day with complete weather counts, including outage days (their weather is
    # valid even though their load isn't). Each date keeps its own month, weekday and
    # holiday, so calendar effects stay realistic.
    d = d.dropna(subset=["tmean_c", "tmean_lag1_c", "dewpoint_mean_c"]).copy()
    d["trend"] = TREND_2025
    # Keep only years with at least 300 usable days (each is one 'weather year').
    full_years = d.groupby("year").size().loc[lambda s: s >= 300].index
    return d[d["year"].isin(full_years)].reset_index(drop=True)


def scenario(base: pd.DataFrame, dt: float) -> pd.DataFrame:
    """The base weather warmed by dt deg C (today and yesterday) at constant relative humidity."""
    s = base.copy()
    s["dewpoint_mean_c"] = warm_dewpoint(base["tmean_c"], base["dewpoint_mean_c"], dt)
    s["tmean_c"] = base["tmean_c"] + dt
    s["tmean_lag1_c"] = base["tmean_lag1_c"] + dt
    return s


def metrics(pred: np.ndarray, years: np.ndarray, months: np.ndarray, threshold: float):
    """Summary statistics of predicted peaks; pred has one row per day, one column per coefficient set."""
    # Each column of pred is one set of coefficients (column 0 = best estimate).
    df = pd.DataFrame(pred)
    # Each weather year's highest daily peak (the annual maximum).
    annual_max = df.groupby(years).max()
    winter = np.isin(months, [12, 1, 2])
    winter_max = df[winter].groupby(years[winter]).max()
    # median_annual_peak     = typical year's maximum
    # peak_1in10             = 90th percentile of annual maxima (exceeded 1 year in 10)
    # median_winter_peak     = typical year's highest Dec-Feb peak
    # days_above_today_1in10 = average days per year above today's 1-in-10-year peak
    return {"median_annual_peak": annual_max.median().to_numpy(),
            "peak_1in10": annual_max.quantile(0.9).to_numpy(),
            "median_winter_peak": winter_max.median().to_numpy(),
            "days_above_today_1in10": (df > threshold).groupby(years).sum().mean().to_numpy()}


def main() -> None:
    """Fit each zone's models, predict every warming scenario with 1,001 coefficient sets, and summarize."""
    rng = np.random.default_rng(SEED)
    data = L.load_data()
    rows = []
    yearly = []  # step 5: one row per zone, model and year
    for zone in L.ZONES:
        # Fit the model exactly as in load_model.py (same years, balance points, method).
        fit_d = data[(data["zone"] == zone) & data["year"].between(*L.FIT_YEARS)].reset_index(drop=True)
        bp = L.select_balance_points(fit_d)
        base = base_weather(zone)
        years, months = base["year"].to_numpy(), base["month"].to_numpy()
        for model in MODELS:
            res, names = L.fit(fit_d, model, bp[model])
            beta, cov = np.asarray(res.params), np.asarray(res.cov_params())
            # Uncertainty: draw 1,000 plausible coefficient sets from the fitted coefficients'
            # estimated distribution (multivariate normal with the Newey-West covariance).
            # Column 0 = best estimate, columns 1..1000 = draws.
            draws = np.column_stack([beta, rng.multivariate_normal(beta, cov, size=N_DRAWS).T])
            # Predicted daily peak for every base day, for each warming level and coefficient set
            # (matrix multiplication: predictors @ coefficients).
            preds = {dt: L.design(scenario(base, dt), model, *bp[model])[names].to_numpy() @ draws
                     for dt in WARMING}
            # 'Today's 1-in-10-year peak' (from the 0 C scenario, best estimate) is the bar that
            # days_above_today_1in10 counts against in every scenario.
            threshold = float(pd.Series(preds[0.0][:, 0]).groupby(years).max().quantile(0.9))
            results = {dt: metrics(p, years, months, threshold) for dt, p in preds.items()}
            r0 = results[0.0]
            # Step 5: each year's summer peak (highest June-August daily peak, the same months
            # as 'summer' in load_model.py) with its own weather (0 C) and with that same weather
            # 1 C warmer. The difference is that year's summer peak increase per 1 C, computed
            # within each coefficient set so it has a 95% range too. Summer only, because a few
            # Central NY years peaked on a cold winter day, which warming lowers.
            jja = np.isin(months, [6, 7, 8])
            max0 = pd.DataFrame(preds[0.0][jja]).groupby(years[jja]).max()
            max1 = pd.DataFrame(preds[1.0][jja]).groupby(years[jja]).max()
            per_c = max1 - max0
            for yr in max0.index:
                d = per_c.loc[yr].to_numpy()
                yearly.append({"zone": zone, "zone_name": L.ZONES[zone], "model": model, "year": int(yr),
                               "summer_peak_mw": round(max0.loc[yr, 0], 1),
                               "summer_peak_increase_mw_per_c": round(d[0], 1),
                               "summer_peak_increase_mw_per_c_lo": round(np.percentile(d[1:], 2.5), 1),
                               "summer_peak_increase_mw_per_c_hi": round(np.percentile(d[1:], 97.5), 1),
                               "summer_peak_increase_pct_per_c": round(100 * d[0] / max0.loc[yr, 0], 2)})
            # One output row per warming level. Point values come from column 0; the 95% range
            # (_lo, _hi) is the 2.5th-97.5th percentile across the 1,000 draws. Changes are
            # computed within each draw, so the range reflects uncertainty in the change itself.
            for dt in WARMING:
                r = results[dt]
                row = {"zone": zone, "zone_name": L.ZONES[zone], "model": model, "warming_c": dt,
                       "weather_years": f"{years.min()}-{years.max()}"}
                for key in ["median_annual_peak", "peak_1in10", "median_winter_peak"]:
                    row[f"{key}_mw"] = round(r[key][0], 1)
                    row[f"{key}_mw_lo"] = round(np.percentile(r[key][1:], 2.5), 1)
                    row[f"{key}_mw_hi"] = round(np.percentile(r[key][1:], 97.5), 1)
                v = r["days_above_today_1in10"]
                row["days_above_today_1in10"] = round(v[0], 2)
                row["days_above_today_1in10_lo"] = round(np.percentile(v[1:], 2.5), 2)
                row["days_above_today_1in10_hi"] = round(np.percentile(v[1:], 97.5), 2)
                for key in ["peak_1in10", "median_winter_peak"]:
                    ch = r[key] - r0[key]
                    pct = 100 * ch / r0[key]
                    row[f"{key}_change_mw"] = round(ch[0], 1)
                    row[f"{key}_change_pct"] = round(pct[0], 2)
                    row[f"{key}_change_pct_lo"] = round(np.percentile(pct[1:], 2.5), 2)
                    row[f"{key}_change_pct_hi"] = round(np.percentile(pct[1:], 97.5), 2)
                row["transformer_capacity_change_pct"] = round(TRANSFORMER_PCT_PER_C * dt, 2)
                rows.append(row)
        print(f"Zone {zone}: done ({len(base):,} base days, {years.min()}-{years.max()})")

    # Save the table and figures, then print the key numbers.
    out = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    out.to_csv(RESULTS / "projections_summary.csv", index=False)
    per_year = pd.DataFrame(yearly)
    per_year.to_csv(RESULTS / "summer_peak_per_c.csv", index=False)
    figures(out)
    figure_summer_per_c(per_year)

    pd.set_option("display.width", 220)
    show = out[["zone", "model", "warming_c", "peak_1in10_mw", "peak_1in10_change_mw", "peak_1in10_change_pct",
                "peak_1in10_change_pct_lo", "peak_1in10_change_pct_hi", "days_above_today_1in10",
                "median_winter_peak_change_pct", "transformer_capacity_change_pct"]]
    print(show.to_string(index=False))
    # Typical year: median over years of the summer peak increase per 1 C, with the range across years.
    g = per_year.groupby(["zone", "model"])
    typical = pd.DataFrame({"median_mw_per_c": g["summer_peak_increase_mw_per_c"].median(),
                            "min_year": g["summer_peak_increase_mw_per_c"].min(),
                            "max_year": g["summer_peak_increase_mw_per_c"].max(),
                            "median_pct_per_c": g["summer_peak_increase_pct_per_c"].median()})
    print("\nSummer peak increase per 1 C (median over years, and the lowest/highest year):")
    print(typical.round(1).to_string())
    print(f"\nSaved {RESULTS / 'projections_summary.csv'}, {RESULTS / 'summer_peak_per_c.csv'}, "
          f"{FIGURES / 'projected_peaks.png'}, {FIGURES / 'peak_frequency.png'}, "
          f"{FIGURES / 'summer_peak_per_c.png'}")


def figures(out: pd.DataFrame) -> None:
    """Draw the two projection figures."""
    # 1) % change in the 1-in-10-year peak
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, zone in zip(axes, L.ZONES):
        color = L.ZONE_COLORS[zone]
        for model, ls, alpha, label in (("M5", "-", 0.18, "M5: curved + dewpoint (central)"),
                                        ("M1", "--", 0.08, "M1: straight line (conservative)")):
            s = out[(out["zone"] == zone) & (out["model"] == model)]
            ax.fill_between(s["warming_c"], s["peak_1in10_change_pct_lo"], s["peak_1in10_change_pct_hi"],
                            color=color, alpha=alpha, lw=0)
            ax.plot(s["warming_c"], s["peak_1in10_change_pct"], color=color, ls=ls, lw=2, marker="o", ms=4,
                    label=label)
        s5 = out[(out["zone"] == zone) & (out["model"] == "M5")]
        ax.plot(s5["warming_c"], s5["transformer_capacity_change_pct"], color="#52514e", lw=1.5, ls=":",
                label="Substation transformer capacity (Meier et al. 2024 rate)")
        ax.axhline(0, color="#9a9994", lw=1)
        last = s5.iloc[-1]
        ax.annotate(f"+{last['peak_1in10_change_mw']:,.0f} MW", (3, last["peak_1in10_change_pct"]),
                    textcoords="offset points", xytext=(-8, 8), ha="right", fontsize=8, color="#0b0b0b")
        ax.set_title(f"Zone {zone}: {L.ZONES[zone]}", loc="left", fontsize=10)
        ax.set_xticks(WARMING, ["0 (today)", "+1", "+2", "+3"])
        ax.set_xlabel("Warming added to past weather (°C)", fontsize=9, color="#52514e")
        L.style(ax)
    axes[0].set_ylabel("Change in 1-in-10-year peak load (%)", fontsize=9, color="#52514e")
    from matplotlib.patches import Patch
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(color="#9a9994", alpha=0.35, lw=0))
    labels.append("Shading: 95% range of 1,000 coefficient draws")
    axes[0].legend(handles, labels, frameon=False, fontsize=7.5, loc="upper left")
    fig.text(0.5, 0.005, "Today's grid held fixed; every day of past weather (J, K: 2005-2025; C: 2002-2025) warmed "
             "uniformly at constant RH. MW label: M5 increase at +3 °C. Darker shading: M5; lighter: M1.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "projected_peaks.png", dpi=200, facecolor="white")
    plt.close(fig)

    # 2) frequency of extreme days
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for zone in L.ZONES:
        color = L.ZONE_COLORS[zone]
        for model, ls in (("M5", "-"), ("M1", "--")):
            s = out[(out["zone"] == zone) & (out["model"] == model)]
            if model == "M5":
                ax.fill_between(s["warming_c"], s["days_above_today_1in10_lo"], s["days_above_today_1in10_hi"],
                                color=color, alpha=0.10, lw=0)
            ax.plot(s["warming_c"], s["days_above_today_1in10"], color=color, ls=ls,
                    lw=2 if model == "M5" else 1.2, marker="o" if model == "M5" else None, ms=4,
                    label=f"Zone {zone}: {L.ZONES[zone]}" if model == "M5" else None)
    ax.plot([], [], color="#52514e", ls="--", lw=1.2, label="Dashed: M1 (straight line), same colors")
    ax.fill_between([], [], [], color="#9a9994", alpha=0.3, lw=0, label="Shading: 95% range (M5)")
    ax.set_xticks(WARMING, ["0 (today)", "+1", "+2", "+3"])
    ax.set_xlabel("Warming added to past weather (°C)", fontsize=9, color="#52514e")
    ax.set_title("Days per year above today's 1-in-10-year peak load", loc="left", fontsize=10)
    ax.set_ylabel("Days per year", fontsize=9, color="#52514e")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    L.style(ax)
    fig.text(0.5, 0.005, "Solid lines: M5 (curved + dewpoint). Threshold: each zone's 1-in-10-year peak today.\n"
             "Shading: 2.5th-97.5th percentile of 1,000 coefficient draws.", ha="center",
             fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "peak_frequency.png", dpi=200, facecolor="white")
    plt.close(fig)


def figure_summer_per_c(per_year: pd.DataFrame) -> None:
    """Figure 3: for each past year, how much its summer peak would rise if it were 1 C warmer."""
    # One panel per zone, each with its own MW scale (NYC's numbers are about 4x Central NY's).
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, zone in zip(axes, L.ZONES):
        color = L.ZONE_COLORS[zone]
        m5 = per_year[(per_year["zone"] == zone) & (per_year["model"] == "M5")]
        m1 = per_year[(per_year["zone"] == zone) & (per_year["model"] == "M1")]
        # M5: one point per year, with a whisker for the 95% range over the coefficient draws.
        err = [m5["summer_peak_increase_mw_per_c"] - m5["summer_peak_increase_mw_per_c_lo"],
               m5["summer_peak_increase_mw_per_c_hi"] - m5["summer_peak_increase_mw_per_c"]]
        ax.errorbar(m5["year"], m5["summer_peak_increase_mw_per_c"], yerr=err, fmt="o", ms=4, color=color,
                    ecolor=color, elinewidth=1, capsize=0, label="M5: curved + dewpoint (point = one year)")
        ax.plot(m1["year"], m1["summer_peak_increase_mw_per_c"], color="#52514e", ls="--", lw=1.2,
                label="M1: straight line")
        ax.axhline(0, color="#9a9994", lw=1)
        med_mw = m5["summer_peak_increase_mw_per_c"].median()
        med_pct = m5["summer_peak_increase_pct_per_c"].median()
        ax.set_title(f"Zone {zone}: {L.ZONES[zone]}\nM5 median: {med_mw:,.0f} MW per °C "
                     f"({med_pct:.1f}% of summer peak)", loc="left", fontsize=10)
        ax.set_xticks(range(2005, 2026, 5))
        ax.set_xlabel("Weather year", fontsize=9, color="#52514e")
        ax.set_ylabel("Summer peak increase per 1 °C (MW)", fontsize=9, color="#52514e")
        # Start every y axis at zero so the panels aren't exaggerated.
        ax.set_ylim(0, m5["summer_peak_increase_mw_per_c_hi"].max() * 1.25)
        L.style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#9a9994", lw=1))
    labels.append("Whiskers: 95% range of 1,000 coefficient draws (M5)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.005, "Summer peak = highest June-August daily peak. Each year's modeled summer peak with its own "
             "weather vs. the same weather 1 °C warmer (constant RH), today's grid.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(FIGURES / "summer_peak_per_c.png", dpi=200, facecolor="white")
    plt.close(fig)


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
