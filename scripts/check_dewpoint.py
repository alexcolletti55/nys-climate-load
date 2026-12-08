"""Data-quality check: are the airport dewpoint records trustworthy enough for the load model?

Motivation: in figures/climate_trends.png, hours with dewpoint >= 70 F drop sharply at both
LaGuardia and Islip around 2006-2012 and then recover. That could be real weather or an
instrument problem (ASOS dewpoint sensors are a known source of artificial steps; Brown and
DeGaetano 2013). This script does not change any data; it runs three checks, (a)-(c),
each explained in comments next to its code.

What it does:
  (a) Summer dewpoint anomalies at every NOAA station (real weather moves them together).
  (b) LaGuardia and Islip minus Central Park, monthly, with the seasonal cycle removed.
  (c) Airports minus nearby Mesonet stations, 2017-2025.

Inputs (data/cleaned/): weather_hourly.parquet (NOAA), mesonet_hourly/, mesonet_stations.csv
Outputs:
    figures/dewpoint_check.png
    results/dewpoint_check_summary.csv   mean differences by period
    results/dewpoint_check_monthly.csv   monthly difference series behind the figure

Run from the repository root:
    python scripts/check_dewpoint.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Input and output folders.
CLEANED = Path("data/cleaned")
RESULTS = Path("results")
FIGURES = Path("figures")

# NOAA station IDs -> names; the three upstate stations serve as a regional reference.
NOAA = {"USW00014732": "LaGuardia", "USW00004781": "Islip", "USW00094728": "Central Park",
        "USW00014735": "Albany", "USW00014771": "Syracuse", "USW00014733": "Buffalo"}
UPSTATE = ["Albany", "Syracuse", "Buffalo"]
MESONET_PAIRS = {  # airport -> nearby Mesonet stations (distance in km)
    "LaGuardia": ["QUEE", "MANH"],     # 7.4, 7.2 km
    "Islip": ["STON"],                 # 14.2 km
    "Central Park": ["MANH"],          # 1.3 km
}
# Periods for the summary table (2006-2012 is the suspicious dip), and the share of
# hours a month needs to count.
PERIODS = [(1996, 2005), (2006, 2012), (2013, 2025)]
MIN_FRAC = 0.90
# First three slots of a colorblind-validated categorical palette, plus neutral gray
COLORS = {"LaGuardia": "#2a78d6", "Islip": "#eb6834", "Central Park": "#1baf7a",
          "Upstate mean": "#52514e"}


def monthly_means(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Monthly mean dewpoint per station, with the count of valid hours."""
    d = df.dropna(subset=["dewpoint_c"]).copy()
    d["month"] = d["time_utc"].dt.tz_convert(None).dt.to_period("M")
    m = d.groupby([key, "month"])["dewpoint_c"].agg(["mean", "size"]).reset_index()
    m["hours_in_month"] = m["month"].dt.days_in_month * 24
    # A month counts only if >= 90% of its hours have a valid dewpoint.
    m.loc[m["size"] < MIN_FRAC * m["hours_in_month"], "mean"] = np.nan
    return m.pivot(index="month", columns=key, values="mean")


def main() -> None:
    """Run the three dewpoint checks, save the summary tables, and draw the 3-panel figure."""
    # Monthly mean dewpoint for every NOAA station and for the Mesonet sites we compare to.
    noaa = pd.read_parquet(CLEANED / "weather_hourly.parquet", columns=["time_utc", "station", "dewpoint_c"])
    noaa["name"] = noaa["station"].map(NOAA)
    noaa_m = monthly_means(noaa, "name")

    meso_ids = sorted({s for v in MESONET_PAIRS.values() for s in v})
    meso = pd.concat([pd.read_parquet(CLEANED / "mesonet_hourly" / f"{s}.parquet",
                                      columns=["time_utc", "station", "dewpoint_c"]) for s in meso_ids])
    meso_m = monthly_means(meso, "station")

    # (a) Summer anomalies: each station's June-August mean minus its 1997-2025 average.
    # Real weather moves all stations together; an instrument problem affects only one.
    # A summer only counts if all three months are valid.
    summer = noaa_m[noaa_m.index.month.isin([6, 7, 8])]
    jja = summer.groupby(summer.index.year).agg(lambda x: x.mean() if x.notna().sum() == 3 else np.nan)
    anom = jja - jja.loc[1997:2025].mean()
    anom["Upstate mean"] = anom[UPSTATE].mean(axis=1, skipna=False)

    # (b) Monthly difference from Central Park, 1996-2025 (Central Park's hourly record is
    # complete from 1996). Subtracting each calendar month's average difference
    # ('deseasonalizing') leaves only unusual changes: an instrument problem shows up as a
    # step or temporary dip that the reference station doesn't share.
    diffs = pd.DataFrame(index=noaa_m.index)
    for st in ["LaGuardia", "Islip"]:
        d = noaa_m[st] - noaa_m["Central Park"]
        d = d[d.index.year >= 1996]
        d = d - d.groupby(d.index.month).transform("mean")
        diffs[f"{st} - Central Park"] = d

    # (c) Airport minus the mean of its nearby Mesonet site(s), from 2017 on. Monthly means
    # avoid any mismatch between airport hourly reports and Mesonet hourly averages.
    meso_diffs = pd.DataFrame(index=noaa_m.index)
    for airport, mids in MESONET_PAIRS.items():
        ref = meso_m[mids].mean(axis=1, skipna=False)
        meso_diffs[f"{airport} - {'/'.join(mids)}"] = noaa_m[airport] - ref
    meso_diffs = meso_diffs[meso_diffs.index.year >= 2017]

    # Summary table: mean and spread of each difference by period (and by year for (c)).
    rows = []
    for col in diffs:
        for y0, y1 in PERIODS:
            x = diffs[col][(diffs.index.year >= y0) & (diffs.index.year <= y1)].dropna()
            rows.append({"comparison": col + " (deseasonalized)", "period": f"{y0}-{y1}",
                         "n_months": len(x), "mean_diff_c": round(x.mean(), 2), "std_c": round(x.std(), 2)})
    for col in meso_diffs:
        x = meso_diffs[col].dropna()
        rows.append({"comparison": col, "period": "2017-2025", "n_months": len(x),
                     "mean_diff_c": round(x.mean(), 2), "std_c": round(x.std(), 2)})
        for y in sorted(set(x.index.year)):
            xy = x[x.index.year == y]
            rows.append({"comparison": col, "period": str(y), "n_months": len(xy),
                         "mean_diff_c": round(xy.mean(), 2), "std_c": round(xy.std(), 2)})
    summary = pd.DataFrame(rows)

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "dewpoint_check_summary.csv", index=False)
    pd.concat([diffs, meso_diffs], axis=1).dropna(how="all").round(3).to_csv(
        RESULTS / "dewpoint_check_monthly.csv", index_label="month")

    # Figure: one panel per check. Each panel title states the question it answers and how to
    # read it; shared styling for all three panels follows.
    ink2 = "#52514e"
    note = dict(fontsize=8, color="#1b1b1b", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    fig, axes = plt.subplots(3, 1, figsize=(10, 12.5))
    fig.suptitle("Are the airport dewpoint records reliable? Three checks", x=0.01, ha="left",
                 fontsize=12, color="#1b1b1b")

    # (a) Do the stations move together?
    ax = axes[0]
    for col in ["LaGuardia", "Islip", "Central Park", "Upstate mean"]:
        s = anom[col].dropna()
        ax.plot(s.index, s.values, color=COLORS[col], lw=2 if col != "Upstate mean" else 1.5,
                ls="-" if col != "Upstate mean" else "--",
                label="Upstate mean (Albany, Syracuse, Buffalo)" if col == "Upstate mean" else col)
    ax.set_title("(a) Do the stations move together? Weather moves every station; a sensor problem moves one alone.\n"
                 "Summer (June-August) mean dewpoint minus each station's own 1997-2025 average, 1973-2025",
                 loc="left", fontsize=10)
    ax.set_ylabel("Departure from average (°C)", fontsize=9, color=ink2)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.8)  # headroom for the legend
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, ncol=4,
              loc="upper left")

    # (b) Does LaGuardia or Islip shift relative to Central Park?
    ax = axes[1]
    for col, c in zip(diffs.columns, ["LaGuardia", "Islip"]):
        s = diffs[col].dropna()
        ax.plot(s.index.to_timestamp(), s.values, color=COLORS[c], lw=0.8, alpha=0.35)
        ax.plot(s.index.to_timestamp(), s.rolling(12, min_periods=9).mean(), color=COLORS[c], lw=2, label=col)
        # Mean of each period (same numbers as dewpoint_check_summary.csv), drawn as a flat
        # dashed segment so a lasting step is easy to see.
        for y0, y1 in PERIODS:
            m = s[(s.index.year >= y0) & (s.index.year <= y1)].mean()
            ax.plot([pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1}-12-31")], [m, m],
                    color=COLORS[c], lw=1.6, ls=(0, (4, 2)))
    ax.axhline(0, color="#9a9994", lw=1)
    ax.axvspan(pd.Timestamp("2006-01-01"), pd.Timestamp("2012-12-31"), color="#e4e3df", alpha=0.6, lw=0)

    def period_mean(col, y0, y1):
        s = diffs[col]
        return s[(s.index.year >= y0) & (s.index.year <= y1)].mean()
    isl = diffs.columns[1]
    lga = diffs.columns[0]
    a, b = period_mean(isl, 2006, 2012), period_mean(isl, 2013, 2025)
    ax.text(pd.Timestamp("2013-03-01"), 1.75, f"Islip: {a:+.2f} → {b:+.2f} °C, a step of {b - a:+.1f} °C after 2012",
            **note)
    a, b = period_mean(lga, 2006, 2012), period_mean(lga, 2013, 2025)
    ax.text(pd.Timestamp("2016-06-01"), -1.05, f"LaGuardia: {a:+.2f} → {b:+.2f} °C, no step", **note)
    ax.set_title("(b) Does LaGuardia or Islip shift relative to Central Park? A sensor change shows up as a lasting step.\n"
                 "Monthly, 1996-2025, seasonal cycle removed (each calendar month's average difference subtracted),\n"
                 "so 0 = the pair's long-run average and only changes in level matter",
                 loc="left", fontsize=10)
    ax.set_ylabel("Difference from Central Park (°C)", fontsize=9, color=ink2)
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    labels = [f"{lab} (thick: 12-month running mean)" for lab in labels]
    handles += [plt.Line2D([], [], color="#9a9994", lw=0.8), plt.Line2D([], [], color=ink2, lw=1.6, ls=(0, (4, 2))),
                Patch(color="#e4e3df", lw=0)]
    labels += ["Thin lines: monthly values", "Dashed: mean of 1996-2005, 2006-2012, 2013-2025",
               "Gray band: 2006-2012 dip in humid hours (see climate_trends.png)"]
    ax.set_ylim(-3.7, 2.5)  # room for the legend below the data
    ax.legend(handles, labels, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              fontsize=8, loc="lower left", ncol=2)

    # (c) Independent check against the NYS Mesonet
    ax = axes[2]
    long_names = {"LaGuardia": "LaGuardia − Queens/Manhattan (QUEE/MANH)",
                  "Islip": "Islip − Stony Brook (STON)",
                  "Central Park": "Central Park − Manhattan (MANH)"}
    for col, c in zip(meso_diffs.columns, MESONET_PAIRS):
        s = meso_diffs[col].dropna()
        ax.plot(s.index.to_timestamp(), s.values, color=COLORS[c], lw=1.5, marker="o", ms=3, label=long_names[c])
    ax.axhline(0, color="#9a9994", lw=1)
    lga_col = meso_diffs.columns[0]
    yr = meso_diffs[lga_col].dropna()
    yr = yr.groupby(yr.index.year).agg(["mean", "size"])
    yr = yr[yr["size"] >= 10]["mean"]  # full years only
    ax.text(pd.Timestamp("2019-01-01"), -1.85,
            f"LaGuardia, annual mean difference: {yr.iloc[0]:+.2f} °C ({yr.index[0]}) → "
            f"{yr.iloc[-1]:+.2f} °C ({yr.index[-1]}), a steady drift", **note)
    ax.set_title("(c) Independent check, 2017-2025: airport minus nearby NYS Mesonet station(s), monthly means.\n"
                 "Seasonal cycle not removed, so regular summer-winter swings are expected; "
                 "a steady drift means one sensor is changing.",
                 loc="left", fontsize=10)
    ax.set_ylabel("Airport minus Mesonet (°C)", fontsize=9, color=ink2)
    ax.set_ylim(-2.1, 1.95)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, ncol=3,
              loc="upper left")

    for ax in axes:
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9a9994")
        ax.tick_params(colors=ink2, labelsize=8)
        ax.set_xlabel("Year", fontsize=9, color=ink2)
    fig.text(0.5, 0.005, "Dewpoint at 2 m, monthly means of hourly data (UTC); a month needs >= 90% valid hours. "
             "Sources: NOAA GHCNh; NYS Mesonet (Brotzge et al. 2020).",
             ha="center", fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.975))
    fig.savefig(FIGURES / "dewpoint_check.png", dpi=200, facecolor="white")
    plt.close(fig)

    print(summary[summary["period"].str.contains("-")].to_string(index=False))
    print(f"\nSaved {FIGURES / 'dewpoint_check.png'}, {RESULTS / 'dewpoint_check_summary.csv'}, "
          f"{RESULTS / 'dewpoint_check_monthly.csv'}")


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
