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

    # Figure: one panel per check, then shared styling for all three panels.
    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    ax = axes[0]
    for col in ["LaGuardia", "Islip", "Central Park", "Upstate mean"]:
        s = anom[col].dropna()
        ax.plot(s.index, s.values, color=COLORS[col], lw=2 if col != "Upstate mean" else 1.5,
                ls="-" if col != "Upstate mean" else "--",
                label="Upstate mean (Albany, Syracuse, Buffalo)" if col == "Upstate mean" else col)
    ax.set_title("(a) Summer (June-August) mean dewpoint anomaly vs. each station's 1997-2025 mean",
                 loc="left", fontsize=10)
    ax.set_ylabel("Anomaly (°C)", fontsize=9, color="#52514e")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.8)  # headroom for the legend
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, ncol=4,
              loc="upper left")

    ax = axes[1]
    for col, c in zip(diffs.columns, ["LaGuardia", "Islip"]):
        s = diffs[col].dropna()
        ax.plot(s.index.to_timestamp(), s.values, color=COLORS[c], lw=0.8, alpha=0.35)
        ax.plot(s.index.to_timestamp(), s.rolling(12, min_periods=9).mean(), color=COLORS[c], lw=2, label=col)
    ax.axhline(0, color="#9a9994", lw=1)
    ax.axvspan(pd.Timestamp("2006-01-01"), pd.Timestamp("2012-12-31"), color="#e4e3df", alpha=0.6, lw=0)
    ax.set_title("(b) Monthly dewpoint difference vs. Central Park, seasonal cycle removed",
                 loc="left", fontsize=10)
    ax.set_ylabel("Difference (°C)", fontsize=9, color="#52514e")
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    labels = [f"{lab} (thick: 12-month running mean)" for lab in labels]
    handles += [plt.Line2D([], [], color="#9a9994", lw=0.8), Patch(color="#e4e3df", lw=0)]
    labels += ["Thin lines: monthly values", "Gray band: 2006-2012 period under examination"]
    ax.set_ylim(bottom=ax.get_ylim()[0] - 0.6)  # room for the legend below the data
    ax.legend(handles, labels, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
              fontsize=8, loc="lower left")

    ax = axes[2]
    for col, c in zip(meso_diffs.columns, MESONET_PAIRS):
        s = meso_diffs[col].dropna()
        ax.plot(s.index.to_timestamp(), s.values, color=COLORS[c], lw=1.5, marker="o", ms=3, label=col)
    ax.axhline(0, color="#9a9994", lw=1)
    ax.set_title("(c) Monthly mean dewpoint, airport minus nearby NYS Mesonet station(s)", loc="left", fontsize=10)
    ax.set_ylabel("Difference (°C)", fontsize=9, color="#52514e")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=8, ncol=3,
              loc="lower left")

    for ax in axes:
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9a9994")
        ax.tick_params(colors="#52514e", labelsize=8)
        ax.set_xlabel("Year", fontsize=9, color="#52514e")
    fig.text(0.5, 0.005, "Dewpoint at 2 m, monthly means of hourly data (UTC); a month needs >= 90% valid hours. "
             "Sources: NOAA GHCNh; NYS Mesonet (Brotzge et al. 2020).",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIGURES / "dewpoint_check.png", dpi=200, facecolor="white")
    plt.close(fig)

    print(summary[summary["period"].str.contains("-")].to_string(index=False))
    print(f"\nSaved {FIGURES / 'dewpoint_check.png'}, {RESULTS / 'dewpoint_check_summary.csv'}, "
          f"{RESULTS / 'dewpoint_check_monthly.csv'}")


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
