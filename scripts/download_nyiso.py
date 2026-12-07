"""Download NYISO Integrated Real-Time Actual Load (P-58C), hourly by zone.

What it does:
  1. Downloads one zip file per month (June 2001 - December 2025) into data/raw/nyiso/zips/.
  2. Unzips each one into daily CSV files in data/raw/nyiso/csv/.
  Months already downloaded are skipped, so the script can be stopped and restarted.

Monthly zip archives from https://mis.nyiso.com/public/P-58Clist.htm
Run from the repository root:
    python scripts/download_nyiso.py
"""
from pathlib import Path
import time
import zipfile

import requests

# Settings. NYISO's archive starts June 2001, so Jan-May 2001 will report 'http 404' (expected).
START_YEAR, END_YEAR = 2001, 2025
# One zip file per month; {y} and {m:02d} are filled in with the year and 2-digit month.
URL = "https://mis.nyiso.com/public/csv/palIntegrated/{y}{m:02d}01palIntegrated_csv.zip"

# Where the downloads go (data/ is ignored by git).
ZIP_DIR = Path("data/raw/nyiso/zips")
CSV_DIR = Path("data/raw/nyiso/csv")


def main() -> None:
    """Download every monthly zip (skipping ones already downloaded) and unzip the daily CSVs."""
    ZIP_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    # Months that could not be downloaded, reported at the end.
    missing = []

    # Loop over every year and month in the study period.
    for y in range(START_YEAR, END_YEAR + 1):
        for m in range(1, 13):
            out = ZIP_DIR / f"{y}{m:02d}_palIntegrated.zip"
            # Only download if we don't already have a non-empty copy, so re-running is fast.
            if not (out.exists() and out.stat().st_size > 0):
                r = requests.get(URL.format(y=y, m=m), timeout=120)
                # 200 = success. Anything else (e.g. 404 = file not found) is recorded and skipped.
                if r.status_code != 200:
                    print(f"{y}-{m:02d}: http {r.status_code}")
                    missing.append(f"{y}-{m:02d}")
                    continue
                out.write_bytes(r.content)
                print(f"{y}-{m:02d}: ok")
                # Short pause between downloads to be polite to NYISO's server.
                time.sleep(0.5)
            # Each monthly zip holds one CSV per day
            with zipfile.ZipFile(out) as z:
                z.extractall(CSV_DIR)

    print(f"\nDone. Missing months: {missing or 'none'}")
    print(f"Daily CSVs are in {CSV_DIR}/ -- next run: python scripts/build_nyiso_hourly.py")


# Runs main() only when this file is run directly (python scripts/download_nyiso.py).
if __name__ == "__main__":
    main()
