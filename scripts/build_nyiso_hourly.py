"""Combine NYISO daily CSVs into one hourly table: one row per hour, one column per zone (MW).

What it does:
  1. Reads every daily NYISO file and converts the local times to UTC.
  2. Reshapes to one column per zone and adds blank rows for hours NYISO never reported.
  3. Removes impossible spikes and dropouts, logging every value removed.
  4. Adds the NYC + Long Island (JK) and statewide (NYCA) totals and saves the table.

Run after download_nyiso.py:
    python scripts/build_nyiso_hourly.py

Output: data/cleaned/nyiso_hourly_load.parquet
    index  time_utc  start of the hour, UTC
    columns A-K      NYISO zones (A=WEST ... J=N.Y.C., K=LONGIL)
            JK       NYC + Long Island (runs back to 2001; J and K separately start Feb 2005)
            NYCA     statewide total
Also: data/cleaned/nyiso_removed_values.csv, a log of every value removed as bad.
Each step is explained in comments next to the code that does it.
"""
from pathlib import Path

import pandas as pd

# Input folder (daily CSVs from download_nyiso.py) and output files.
CSV_DIR = Path("data/raw/nyiso/csv")
OUT = Path("data/cleaned/nyiso_hourly_load.parquet")
REMOVED_LOG = Path("data/cleaned/nyiso_removed_values.csv")

# Screening thresholds for bad values (used in step 6).
SPIKE_FACTOR = 2.0        # remove values above SPIKE_FACTOR x the zone's 99.9th percentile
DROPOUT_FRACTION = 0.4    # remove values below this fraction of the centered 49-hour median
MEDIAN_WINDOW_H = 49

# NYISO zone names in the raw files -> zone letters used in this project.
# N.Y.C._LONGIL is the combined NYC + Long Island zone NYISO reported until Jan 2005.
ZONES = {
    "WEST": "A", "GENESE": "B", "CENTRL": "C", "NORTH": "D", "MHK VL": "E",
    "CAPITL": "F", "HUD VL": "G", "MILLWD": "H", "DUNWOD": "I",
    "N.Y.C.": "J", "LONGIL": "K", "N.Y.C._LONGIL": "JK_combined",
}


def main() -> None:
    """Build the cleaned hourly load table (steps 1-8 below)."""
    # Step 1: read every daily CSV and stack them into one long table
    # (columns include Time Stamp, Time Zone, Name = zone, Integrated Load = MW).
    files = sorted(CSV_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSVs in {CSV_DIR}. Run download_nyiso.py first.")
    print(f"Reading {len(files):,} daily files...")
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    # Step 2: convert NYISO's local hour-beginning times to UTC. EST is UTC-5 and EDT is
    # UTC-4, so add 5 or 4 hours. Using the EST/EDT label (not a clock rule) handles the
    # repeated hour when daylight saving ends.
    offset_h = df["Time Zone"].map({"EST": 5, "EDT": 4})
    if offset_h.isna().any():
        raise SystemExit(f"Unexpected Time Zone labels: {df.loc[offset_h.isna(), 'Time Zone'].unique()}")
    local = pd.to_datetime(df["Time Stamp"], format="%m/%d/%Y %H:%M:%S")
    df["time_utc"] = (local + pd.to_timedelta(offset_h, unit="h")).dt.tz_localize("UTC")

    # Step 3: translate zone names to letters (A-K).
    unknown = set(df["Name"]) - set(ZONES)
    if unknown:
        print("Warning: unknown zone names ignored:", unknown)
    df["zone"] = df["Name"].map(ZONES)

    # Step 4: reshape from 'long' (one row per zone-hour) to 'wide' (one row per hour,
    # one column per zone). If an hour appears twice for a zone, the values are averaged.
    wide = df.pivot_table(index="time_utc", columns="zone", values="Integrated Load", aggfunc="mean")
    wide.columns.name = None

    # Step 5: zero load is a reporting error, not real, so set it to missing (NaN).
    # Then add a row for every hour in the record, so hours NYISO never reported appear
    # as blank rows instead of silently disappearing.
    wide = wide.mask(wide <= 0)
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="h", tz="UTC", name="time_utc")
    n_absent = len(full.difference(wide.index))
    wide = wide.reindex(full)

    # Step 6: screen each zone for impossible spikes and dropouts before building totals.
    # Unusually HIGH but plausible values (e.g. early heat waves) are deliberately kept.
    # This does NOT catch multi-day outages (Sandy, Irene): those drag the rolling median
    # down with them, so they are flagged in build_zone_daily.py instead.
    # 'cap' = spike threshold; 'med' = median of the surrounding 49 hours (about 2 days).
    # Values above the cap or below 40% of the median are removed and logged so every
    # removal can be checked. Example caught: zone D (North) = 15,160 MW on 2001-10-24
    # vs a typical ~700 MW.
    removed = []
    for z in [c for c in wide.columns]:
        s = wide[z]
        cap = SPIKE_FACTOR * s.quantile(0.999)
        med = s.rolling(MEDIAN_WINDOW_H, center=True, min_periods=12).median()
        spike = s > cap
        drop = s < DROPOUT_FRACTION * med
        for kind, mask in (("spike", spike), ("dropout", drop)):
            if mask.any():
                removed.append(pd.DataFrame({"zone": z, "type": kind, "load_mw": s[mask],
                                             "median_49h_mw": med[mask].round(1)}))
        wide.loc[spike | drop, z] = float("nan")
    if removed:
        log = pd.concat(removed).rename_axis("time_utc").reset_index()
        REMOVED_LOG.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(REMOVED_LOG, index=False)
        print("Values removed by screening (zone, type):")
        print(log.groupby(["zone", "type"]).size().to_string())
        print(f"Full list saved to {REMOVED_LOG}")

    # Step 7: totals. JK = NYC + Long Island; before 2005 J and K don't exist separately,
    # so fill JK from NYISO's combined zone. NYCA (statewide) = zones A-I + JK; min_count
    # means the total is left blank if any zone is missing, rather than silently too low.
    wide["JK"] = (wide["J"] + wide["K"]).fillna(wide["JK_combined"])
    single = [z for z in "ABCDEFGHI"]
    wide["NYCA"] = wide[single].sum(axis=1, min_count=len(single)) + wide["JK"]
    wide = wide[[*"ABCDEFGHIJK", "JK", "NYCA"]]

    # Step 8: print a summary so problems are visible, then save.
    print(f"{len(wide):,} hours, {wide.index.min()} to {wide.index.max()}")
    print(f"Hours NYISO did not report: {n_absent}; zero readings set to missing: "
          f"{int((df['Integrated Load'] <= 0).sum())} values")
    print("Missing hours per column:\n", wide.isna().sum().to_string())
    print("J and K start:", wide["J"].first_valid_index())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(OUT)
    print(f"Saved {OUT}")


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
