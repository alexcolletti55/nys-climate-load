"""Robustness check: is one airport station a good enough stand-in for a zone's weather?

Fits the same load models twice on the SAME days (2018-2025): once with the single airport
station (as in load_model.py) and once with the average of the NYS Mesonet stations in the
zone. Also draws a heat-wave snapshot of temperatures across NYC and Long Island. Each step
is explained in comments next to the code that does it.

What it does:
  1. Builds each zone's daily weather from the average of its Mesonet stations.
  2. Fits M1 and M5 on identical days with airport weather and with Mesonet weather, and
     compares cooling sensitivity and out-of-sample error.
  3. Plots temperatures across NYC and Long Island at the peak hour of NYC's three
     highest-load days.

Inputs:  data/processed/zone_daily.parquet, data/cleaned/mesonet_hourly/, data/cleaned/weather_hourly.parquet
Outputs:
    results/mesonet_comparison.csv       sensitivities (full 2018-2025 fit) and out-of-sample
                                         accuracy (train 2018-2022, test 2023-2025), airport vs. Mesonet
    results/mesonet_zone_stations.csv    which Mesonet stations represent each zone
    figures/mesonet_comparison.png
    figures/heatwave_snapshot.png        station temperatures across NYC and Long Island at the
                                         hour of NYC's three highest peaks, 2018-2025

Run from the repository root (reuses functions from scripts/load_model.py):
    python scripts/mesonet_comparison.py
"""
from math import ceil
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Import load_model.py as L so this comparison uses exactly the same model code.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_model as L  # noqa: E402

CLEANED = Path("data/cleaned")
MESO_DIR = CLEANED / "mesonet_hourly"
RESULTS = Path("results")
FIGURES = Path("figures")
LOCAL_TZ = "America/New_York"

# Mesonet stations averaged to represent each zone:
#   J = the five borough stations
#   K = all three Long Island stations (Nassau: WANT; Suffolk: STON, SOUT)
#   C = six stations within ~55 km of Syracuse and west of Oneida County. This is an
#       APPROXIMATION of NYISO's Central zone, whose boundaries are not county lines.
ZONE_STATIONS = {
    "J": ["BKLN", "BRON", "MANH", "QUEE", "STAT"],
    "K": ["WANT", "STON", "SOUT"],
    "C": ["FAYE", "CSQR", "JORD", "TULL", "OSWE", "SCIP"],   # approximate Central zone
}
# NOAA stations shown on the heat-wave snapshot.
AIRPORTS = {"USW00014732": "LaGuardia", "USW00094728": "Central Park", "USW00004781": "Islip"}
AIRPORT_MARKERS = {"LaGuardia": "D", "Central Park": "s", "Islip": "^"}   # one shape per NOAA station
# Settings: an hour's zone average needs >= 60% of the zone's stations reporting;
# years used (the Mesonet record is complete from 2018); models compared; plot styles.
MIN_STATION_FRAC = 0.6
YEARS, TRAIN, TEST = (2018, 2025), (2018, 2022), (2023, 2025)
MODELS = ["M1", "M5"]
VERSION_STYLE = {"Airport": ("#52514e", "o"), "Mesonet": ("#6250d6", "s")}


def mesonet_zone_daily(zone: str) -> pd.DataFrame:
    """Daily weather for one zone from the average of its Mesonet stations."""
    stations = ZONE_STATIONS[zone]
    h = pd.concat([pd.read_parquet(MESO_DIR / f"{s}.parquet", columns=["time_utc", "temp_c", "dewpoint_c"])
                   for s in stations])
    # Hourly zone value = mean across the zone's stations, kept only if >= 60% of them
    # report. Mesonet hours are already labeled by their start, matching NYISO's load.
    g = h.groupby("time_utc")
    z = pd.DataFrame({"temp_c": g["temp_c"].mean(), "dewpoint_c": g["dewpoint_c"].mean(),
                      "n_t": g["temp_c"].count(), "n_d": g["dewpoint_c"].count()})
    need = ceil(MIN_STATION_FRAC * len(stations))
    z.loc[z["n_t"] < need, "temp_c"] = np.nan
    z.loc[z["n_d"] < need, "dewpoint_c"] = np.nan
    # Daily values over local calendar days; a day needs >= 18 valid hours
    # (same rule as build_zone_daily.py).
    local_day = z.index.tz_convert(LOCAL_TZ).tz_localize(None).normalize()
    g = z.groupby(local_day)
    d = pd.DataFrame({"tmean_c": g["temp_c"].mean(), "dewpoint_mean_c": g["dewpoint_c"].mean(),
                      "n_t": g["temp_c"].count(), "n_d": g["dewpoint_c"].count()})
    d.loc[d["n_t"] < 18, "tmean_c"] = np.nan
    d.loc[d["n_d"] < 18, "dewpoint_mean_c"] = np.nan
    # Make sure every date is present so shift(1) really gives the previous day.
    d = d.asfreq("D")
    d["tmean_lag1_c"] = d["tmean_c"].shift(1)
    d.index.name = "date"
    return d[["tmean_c", "tmean_lag1_c", "dewpoint_mean_c"]].reset_index()


def zone_versions(zd: pd.DataFrame, zone: str) -> dict:
    """Two versions of one zone's modeling table that differ only in their weather source."""
    # Same day selection as load_model.py: no outages, no COVID lockdown; same time trend.
    base = zd[(zd["zone"] == zone) & zd["year"].between(*YEARS) & ~zd["exclude"] & ~zd["covid_lockdown"]].copy()
    base["trend"] = base["year"] - 2015 + (base["date"].dt.day_of_year - 1) / 365.25
    wx_cols = ["tmean_c", "tmean_lag1_c", "dewpoint_mean_c"]
    meso = mesonet_zone_daily(zone).rename(columns={c: f"{c}_m" for c in wx_cols})
    base = base.merge(meso, on="date", how="left")
    # Keep only days where BOTH weather sources are complete, so the two versions use
    # identical days and any difference comes from the weather data alone.
    ok = base[["peak_mw", *wx_cols, *[f"{c}_m" for c in wx_cols]]].notna().all(axis=1)
    base = base[ok].reset_index(drop=True)
    # 'Airport' keeps the airport weather; 'Mesonet' swaps in the Mesonet zone average.
    airport = base.copy()
    mesonet = base.copy()
    for c in wx_cols:
        mesonet[c] = base[f"{c}_m"]
    out = {}
    for name, df in (("Airport", airport), ("Mesonet", mesonet)):
        df = df.copy()
        df["hi_mean_c"] = df["tmean_c"]          # placeholder: M3 is not used in this comparison
        df["hi_mean_lag1_c"] = df["tmean_lag1_c"]
        out[name] = df
    return out


def evaluate(versions: dict, zone: str) -> list[dict]:
    """Fit M1 and M5 to both versions: out-of-sample error and full-period cooling sensitivity."""
    rows = []
    # Same models and balance-point search as load_model.py (M3 is not used here).
    # Zone J's absolute accuracy is still affected by the post-COVID level shift, but both
    # versions share it, so the comparison is fair.
    for version, df in versions.items():
        train = df[df["year"].between(*TRAIN)].reset_index(drop=True)
        test = df[df["year"].between(*TEST)].reset_index(drop=True)
        top = test["peak_mw"] >= test["peak_mw"].quantile(0.95)
        bp_train = L.select_balance_points(train)
        bp_full = L.select_balance_points(df)
        jja = df["month"].isin([6, 7, 8])
        t_mean, summer_peak = float(df.loc[jja, "tmean_c"].mean()), float(df.loc[jja, "peak_mw"].mean())
        for model in MODELS:
            # (1) Out-of-sample: balance points and coefficients from the training years only.
            # err = actual - predicted (positive = model predicted too low).
            tc, th, td0 = bp_train[model]
            Xtr = L.design(train, model, tc, th, td0)
            res_tr = sm.OLS(train["peak_mw"].to_numpy(), Xtr).fit()
            err = test["peak_mw"].to_numpy() - res_tr.predict(L.design(test, model, tc, th, td0)[Xtr.columns]).to_numpy()
            # (2) Cooling sensitivity from the full 2018-2025 fit, with its 95% CI.
            res, names = L.fit(df, model, bp_full[model])
            est, lo, hi, pct, pct_ci = L.sustained(res, names, summer_peak, t_mean, bp_full[model][0])
            rows.append({
                "zone": zone, "version": version, "model": model, "n_days": len(df),
                "stations": ", ".join(ZONE_STATIONS[zone]) if version == "Mesonet" else L.ZONES[zone],
                "cooling_balance_point_c": bp_full[model][0], "heating_balance_point_c": bp_full[model][1],
                "humidity_dewpoint_threshold_c": bp_full[model][2],
                "cooling_sensitivity_mw_per_c": round(est, 1), "cooling_sensitivity_ci95_low": round(lo, 1), "cooling_sensitivity_ci95_high": round(hi, 1),
                "cooling_sensitivity_pct_of_summer_peak": round(pct, 2), "cooling_sensitivity_pct_ci95_halfwidth": round(pct_ci, 2),
                "r_squared_full_period": round(res.rsquared, 3),
                "test_rmse_mw": round(np.sqrt(np.mean(err ** 2)), 1),
                "test_rmse_pct_of_mean_peak": round(100 * np.sqrt(np.mean(err ** 2)) / test["peak_mw"].mean(), 2),
                "test_top5pct_days_rmse_mw": round(np.sqrt(np.mean(err[top] ** 2)), 1),
                "test_top5pct_days_rmse_pct": round(100 * np.sqrt(np.mean(err[top] ** 2)) / test.loc[top, "peak_mw"].mean(), 2),
                "test_top5pct_days_bias_mw": round(np.mean(err[top]), 1),
            })
    return rows


def fig_comparison(res: pd.DataFrame, out: Path) -> None:
    """Figure: airport vs Mesonet for M5 (sensitivity, test error on all days and top-5% days)."""
    r = res[res["model"] == "M5"]
    # (column, panel title, x-axis label, draw 95% CI?)
    panels = [("cooling_sensitivity_pct_of_summer_peak", "Cooling sensitivity (model M5)",
               "% of mean summer daily peak per °C", True),
              ("test_rmse_pct_of_mean_peak", "Test error, all days (lower is better)",
               "RMSE, % of mean daily peak", False),
              ("test_top5pct_days_rmse_pct", "Test error, 5% highest-load days (lower is better)",
               "RMSE, % of those days' mean peak", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (col, title, xlabel, ci) in zip(axes, panels):
        for i, zone in enumerate(L.ZONES):
            for k, version in enumerate(["Airport", "Mesonet"]):
                row = r[(r["zone"] == zone) & (r["version"] == version)].iloc[0]
                color, marker = VERSION_STYLE[version]
                y = i + (k - 0.5) * 0.3
                if ci:
                    ax.errorbar(row[col], y, xerr=row["cooling_sensitivity_pct_ci95_halfwidth"], fmt="none", ecolor=color, lw=1.5)
                ax.scatter(row[col], y, color=color, marker=marker, s=45, zorder=3,
                           label=version if i == 0 else None)
        ax.set_yticks(range(len(L.ZONES)), [f"Zone {z}\n{L.ZONES[z].split(' (')[0]}" for z in L.ZONES])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel(xlabel, fontsize=9, color="#52514e")
        L.style(ax)
        ax.grid(axis="x", color="#e4e3df", lw=0.6)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("NYISO load zone", fontsize=9, color="#52514e")
    handles = [plt.Line2D([], [], color=VERSION_STYLE["Airport"][0], marker=VERSION_STYLE["Airport"][1], ls="",
                          label="Airport station"),
               plt.Line2D([], [], color=VERSION_STYLE["Mesonet"][0], marker=VERSION_STYLE["Mesonet"][1], ls="",
                          label="Mesonet zone average"),
               plt.Line2D([], [], color="#52514e", lw=1.5, label="95% CI")]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.5, 0.01, "Same days for both versions (2018-2025). Sensitivity: fit on 2018-2025 with 95% CI (Newey-West); "
             "test error: trained 2018-2022, tested 2023-2025.",
             ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_snapshot(zd: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Figure: temperatures across NYC and Long Island at the peak hour of NYC's 3 highest-load days."""
    # Zone J's three highest-load days in 2018-2025 (outages excluded). Stations are plotted
    # by longitude, west to east. Returns the plotted values for the printed summary.
    j = zd[(zd["zone"] == "J") & zd["year"].between(*YEARS) & ~zd["exclude"]].dropna(subset=["peak_mw"])
    days = j.nlargest(3, "peak_mw")
    stations = pd.read_csv(CLEANED / "mesonet_stations.csv").set_index("station")
    meso_ids = ZONE_STATIONS["J"] + ZONE_STATIONS["K"]
    meso = pd.concat([pd.read_parquet(MESO_DIR / f"{s}.parquet", columns=["time_utc", "station", "temp_c"])
                      for s in meso_ids])
    air = pd.read_parquet(CLEANED / "weather_hourly.parquet", columns=["time_utc", "station", "temp_c"])
    air = air[air["station"].isin(AIRPORTS)]
    air_lonlat = {"USW00014732": (-73.880, 40.779), "USW00094728": (-73.969, 40.779), "USW00004781": (-73.102, 40.794)}

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (_, day) in zip(axes, days.sort_values("date").iterrows()):
        # The day's peak hour in local time, converted to UTC to look up the observations.
        hour_local = pd.Timestamp(day["date"]) + pd.Timedelta(hours=int(day["peak_hour_local"]))
        hour_utc = hour_local.tz_localize(LOCAL_TZ).tz_convert("UTC")
        # Mesonet stations: colored circles by zone (codes listed in the caption; labels would overlap).
        for s in meso_ids:
            v = meso[(meso["station"] == s) & (meso["time_utc"] == hour_utc)]["temp_c"]
            if len(v) and np.isfinite(v.iloc[0]):
                lon, lat = stations.loc[s, "longitude"], stations.loc[s, "latitude"]
                zone = "J" if s in ZONE_STATIONS["J"] else "K"
                ax.scatter(lon, v.iloc[0], color=L.ZONE_COLORS[zone], s=40, zorder=3, edgecolor="white", lw=0.8)
                rows.append({"date": day["date"].date(), "hour_local": int(day["peak_hour_local"]), "site": s,
                             "type": "Mesonet", "zone": zone, "longitude": lon, "temp_c": round(float(v.iloc[0]), 1)})
        # NOAA stations: black, one marker shape each (see legend). Average of the H and H+1 reports,
        # as in build_zone_daily.py.
        for sid, name in AIRPORTS.items():
            a = air[(air["station"] == sid) & air["time_utc"].isin([hour_utc, hour_utc + pd.Timedelta("1h")])]["temp_c"]
            if len(a):
                lon = air_lonlat[sid][0]
                t = float(a.mean())
                ax.scatter(lon, t, color="#0b0b0b", marker=AIRPORT_MARKERS[name], s=55, zorder=4,
                           edgecolor="white", lw=0.8)
                rows.append({"date": day["date"].date(), "hour_local": int(day["peak_hour_local"]), "site": name,
                             "type": "Airport", "zone": "J" if sid != "USW00004781" else "K",
                             "longitude": lon, "temp_c": round(t, 1)})
        h = int(day["peak_hour_local"])
        ax.set_title(f"{day['date']:%b %d, %Y}, {h}:00-{h + 1}:00 EDT  "
                     f"(NYC peak {day['peak_mw']:,.0f} MW)", loc="left", fontsize=9.5)
        ax.set_xlabel("Longitude (°), west → east", fontsize=9, color="#52514e")
        L.style(ax)
    axes[0].set_ylabel("2-m air temperature at NYC peak hour (°C)", fontsize=9, color="#52514e")
    handles = [plt.Line2D([], [], color=L.ZONE_COLORS["J"], marker="o", ls="", label="Mesonet station, NYC (zone J)"),
               plt.Line2D([], [], color=L.ZONE_COLORS["K"], marker="o", ls="", label="Mesonet station, Long Island (zone K)")]
    handles += [plt.Line2D([], [], color="#0b0b0b", marker=m, ls="", label=f"NOAA: {n}")
                for n, m in AIRPORT_MARKERS.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=8)
    fig.text(0.5, 0.005, "NYC's three highest-load days, 2018-2025; each point is one station's mean temperature over the "
             "peak hour.\nMesonet stations: J = BKLN, BRON, MANH, QUEE, STAT; K = WANT, STON, SOUT. "
             "Sources: NYS Mesonet (Brotzge et al. 2020), NOAA GHCNh, NYISO.", ha="center", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(rows)


def main() -> None:
    """Run the airport-vs-Mesonet comparison for each zone, save the tables, and draw both figures."""
    # Step 1: compare airport and Mesonet versions for each zone.
    zd = pd.read_parquet(L.PROCESSED / "zone_daily.parquet")
    rows = []
    for zone in L.ZONES:
        rows += evaluate(zone_versions(zd, zone), zone)
        print(f"Zone {zone}: done")
    res = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "mesonet_comparison.csv", index=False)
    stations = pd.read_csv(CLEANED / "mesonet_stations.csv")
    # Step 2: save which Mesonet stations represent each zone (with location and completeness).
    zs = pd.concat([stations[stations["station"].isin(v)].assign(zone=z) for z, v in ZONE_STATIONS.items()])
    zs[["zone", "station", "latitude", "longitude", "elevation_m", "first_valid_utc", "pct_hours_complete"]].to_csv(
        RESULTS / "mesonet_zone_stations.csv", index=False)
    # Step 3: figures, then print the key numbers and the temperature spread on the peak days.
    fig_comparison(res, FIGURES / "mesonet_comparison.png")
    snap = fig_snapshot(zd, FIGURES / "heatwave_snapshot.png")

    pd.set_option("display.width", 220)
    print(res[["zone", "version", "model", "n_days", "cooling_sensitivity_mw_per_c", "cooling_sensitivity_ci95_low", "cooling_sensitivity_ci95_high",
               "cooling_sensitivity_pct_of_summer_peak", "test_rmse_pct_of_mean_peak", "test_top5pct_days_rmse_pct", "test_top5pct_days_bias_mw"]]
          .to_string(index=False))
    spread = snap.groupby("date")["temp_c"].agg(["min", "max"])
    print("\nHeat-wave snapshot, temperature spread across sites (°C):")
    print((spread.assign(range_c=spread["max"] - spread["min"])).round(1).to_string())
    print(f"\nSaved results/mesonet_comparison.csv, results/mesonet_zone_stations.csv, "
          f"figures/mesonet_comparison.png, figures/heatwave_snapshot.png")


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
