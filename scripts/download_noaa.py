"""Download NOAA GHCNh (hourly) and GHCN-Daily data for stations representing NYISO zones.

What it does:
  1. For each of the six stations, downloads daily Tmax/Tmin for 1950-2025 (GHCN-Daily).
  2. Downloads one hourly file per station per year for 1973-2025 (GHCNh).
  3. Lists any files NOAA doesn't have (e.g. Central Park hourly for 1983 and 1985-1994).

Run from the repository root:
    python scripts/download_noaa.py

Files are saved under data/raw/ (ignored by git). Re-running skips files that already exist,
so you can stop and restart safely.
"""
from pathlib import Path
import time

import requests

# Station ID -> description. IDs follow NOAA's "USW000" + WBAN pattern.
# Islip and JFK were verified; confirm others in the GHCNh station list if a station
# comes back "missing" for every year:
# https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh-station-list.txt
STATIONS = {
    "USW00014732": "LaGuardia (Zone J)",
    "USW00094728": "Central Park (Zone J, long climate record)",
    "USW00004781": "Islip MacArthur (Zone K)",
    "USW00014771": "Syracuse (Zone C)",
    "USW00014733": "Buffalo (Zone A)",
    "USW00014735": "Albany (Zone F)",
}

# Years to download. range(1973, 2026) means 1973 through 2025 (the end is excluded).
HOURLY_YEARS = range(1973, 2026)          # GHCNh: temperature + dewpoint + RH
DAILY_START, DAILY_END = "1950-01-01", "2025-12-31"   # GHCN-Daily: Tmax/Tmin

# Where the downloads go (data/ is ignored by git).
RAW = Path("data/raw")
HOURLY_DIR = RAW / "ghcnh"
DAILY_DIR = RAW / "ghcnd"

# Download addresses. {s} = station ID, {y} = year, {a}/{b} = start/end dates.
# Hourly: one pipe-separated (.psv) file per station per year.
# Daily: one CSV per station covering all years; units=standard returns deg F.
HOURLY_URL = ("https://www.ncei.noaa.gov/oa/global-historical-climatology-network/"
              "hourly/access/by-year/{y}/psv/GHCNh_{s}_{y}.psv")
DAILY_URL = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries"
             "&stations={s}&startDate={a}&endDate={b}&dataTypes=TMAX,TMIN"
             "&units=standard&format=csv")


def fetch(url: str, out: Path) -> str:
    """Download url to out unless it already exists. Returns a status string."""
    if out.exists() and out.stat().st_size > 0:
        return "skip"
    # Try up to 3 times, waiting 5 s between tries, in case of a temporary network error.
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=180)
        except requests.RequestException as exc:
            status = f"error ({exc.__class__.__name__})"
            time.sleep(5)
            continue
        if r.status_code == 200:
            out.write_bytes(r.content)
            return "ok"
        # 404 = NOAA has no file for that station-year (e.g. Central Park 1985-1994); don't retry.
        if r.status_code == 404:
            return "missing (404)"
        status = f"http {r.status_code}"
        time.sleep(5)
    return status


def main() -> None:
    """Download the daily file and every yearly hourly file for each station, then list what failed."""
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    log = []

    # For each station: one daily file, then one hourly file per year.
    for sid, name in STATIONS.items():
        print(f"\n=== {sid}  {name} ===")

        status = fetch(DAILY_URL.format(s=sid, a=DAILY_START, b=DAILY_END),
                       DAILY_DIR / f"{sid}_daily.csv")
        print(f"  daily {DAILY_START[:4]}-{DAILY_END[:4]}: {status}")
        log.append((sid, "daily", status))

        for y in HOURLY_YEARS:
            status = fetch(HOURLY_URL.format(s=sid, y=y), HOURLY_DIR / f"{sid}_{y}.psv")
            if status != "skip":
                print(f"  hourly {y}: {status}")
                time.sleep(0.5)  # be polite to NOAA's server
            log.append((sid, y, status))

    # Collect every file that failed (missing, error, or other HTTP status) and print them.
    missing = [(s, y) for s, y, st in log if st.startswith(("missing", "error", "http"))]
    print(f"\nDone. {len(missing)} files not downloaded.")
    for s, y in missing:
        print(f"  {s} {y}")


# Runs main() only when this file is run directly (python scripts/download_noaa.py).
if __name__ == "__main__":
    main()
