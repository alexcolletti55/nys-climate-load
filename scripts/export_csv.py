"""Write CSV copies of the cleaned data so it can be opened in Excel or a text editor.

The analysis scripts read the Parquet files; these CSVs are for viewing only. Each table
gets a time_local column (America/New_York, with daylight saving) next to time_utc, and
NOAA station IDs get readable names. Hourly NOAA weather is split into one file per
station so every file stays under Excel's 1,048,576-row limit.

Output (all under data/cleaned/csv/, ignored by git):
    nyiso_hourly_load.csv          hourly load (MW) by zone, A-K, JK, NYCA
    weather_daily.csv              NOAA GHCN-Daily Tmax/Tmin (deg C), all stations
    weather_hourly/<station>.csv   NOAA GHCNh hourly weather, one file per station
    mesonet_hourly/<site>.csv      NYS Mesonet hourly weather, one file per site

Files that are already newer than their Parquet source are skipped, so the script can be
stopped and re-run.

Run from the repository root (after the cleaning scripts):
    python scripts/export_csv.py
"""
from pathlib import Path

import pandas as pd

# Input folder (cleaned Parquet files) and output folder for the CSV copies.
CLEANED = Path("data/cleaned")
OUT = CLEANED / "csv"
LOCAL_TZ = "America/New_York"
FLOAT_FMT = "%.6g"   # avoids long float32 tails like 440.579987

# NOAA station IDs -> readable names (added as a column and used as file names).
NOAA_NAMES = {
    "USW00014732": "LaGuardia", "USW00004781": "Islip", "USW00014771": "Syracuse",
    "USW00094728": "Central Park", "USW00014733": "Buffalo", "USW00014735": "Albany",
}


def up_to_date(target: Path, source: Path) -> bool:
    """True if the CSV already exists and is newer than its Parquet source (skip it)."""
    return target.exists() and target.stat().st_mtime > source.stat().st_mtime


def write_csv(df: pd.DataFrame, dst: Path) -> None:
    """Write a CSV safely (temporary file first, then rename)."""
    # Writing to a temporary name first means an interrupted run never leaves a half-written
    # CSV that looks complete (and would be skipped next time).
    tmp = dst.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, float_format=FLOAT_FMT)
    tmp.replace(dst)


def add_local_time(df: pd.DataFrame) -> pd.DataFrame:
    """Add a New York local-time column next to time_utc."""
    # Local time is labeled EST or EDT; both times are written as plain text so Excel
    # doesn't reformat them.
    local = df["time_utc"].dt.tz_convert(LOCAL_TZ)
    df.insert(df.columns.get_loc("time_utc") + 1, "time_local", local.dt.strftime("%Y-%m-%d %H:%M %Z"))
    df["time_utc"] = df["time_utc"].dt.strftime("%Y-%m-%d %H:%M")
    return df


def export_nyiso() -> None:
    """Hourly NYISO load: one file, one row per hour, one column per zone."""
    src, dst = CLEANED / "nyiso_hourly_load.parquet", OUT / "nyiso_hourly_load.csv"
    if up_to_date(dst, src):
        return print(f"skip {dst}")
    df = add_local_time(pd.read_parquet(src).rename_axis("time_utc").reset_index())
    write_csv(df, dst)
    print(f"wrote {dst} ({len(df):,} rows)")


def export_weather_daily() -> None:
    """NOAA daily Tmax/Tmin for all stations in one file, with station names."""
    src, dst = CLEANED / "weather_daily.parquet", OUT / "weather_daily.csv"
    if up_to_date(dst, src):
        return print(f"skip {dst}")
    df = pd.read_parquet(src)
    df.insert(2, "station_name", df["station"].map(NOAA_NAMES))
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    write_csv(df, dst)
    print(f"wrote {dst} ({len(df):,} rows)")


def export_weather_hourly() -> None:
    """NOAA hourly weather, one file per station (each fits within Excel's row limit)."""
    src = CLEANED / "weather_hourly.parquet"
    (OUT / "weather_hourly").mkdir(exist_ok=True)
    targets = {sid: OUT / "weather_hourly" / f"{name.replace(' ', '_')}.csv" for sid, name in NOAA_NAMES.items()}
    if all(up_to_date(t, src) for t in targets.values()):
        return print("skip weather_hourly/")
    df = pd.read_parquet(src)
    for sid, dst in targets.items():
        part = add_local_time(df[df["station"] == sid].copy())
        part.insert(part.columns.get_loc("station") + 1, "station_name", NOAA_NAMES[sid])
        write_csv(part, dst)
        print(f"wrote {dst} ({len(part):,} rows)")


def export_mesonet() -> None:
    """Mesonet hourly weather, one file per site; only sites that changed are rewritten."""
    src_dir, dst_dir = CLEANED / "mesonet_hourly", OUT / "mesonet_hourly"
    dst_dir.mkdir(exist_ok=True)
    files = sorted(src_dir.glob("*.parquet"))
    done = 0
    for src in files:
        dst = dst_dir / f"{src.stem}.csv"
        if up_to_date(dst, src):
            continue
        write_csv(add_local_time(pd.read_parquet(src)), dst)
        done += 1
    print(f"mesonet_hourly/: wrote {done}, {len(files) - done} already up to date")


def main() -> None:
    """Write all four sets of CSV copies."""
    OUT.mkdir(parents=True, exist_ok=True)
    export_nyiso()
    export_weather_daily()
    export_weather_hourly()
    export_mesonet()
    print(f"Done. CSV copies are in {OUT}/")


# Runs main() only when this file is run directly.
if __name__ == "__main__":
    main()
