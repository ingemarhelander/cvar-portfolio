"""Download and parse daily data from the Kenneth R. French Data Library."""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_french(name):
    """Return the CSV text of a French data set. The zip file is cached in data/."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"{name}.zip"
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL + f"{name}.zip", path)
    with zipfile.ZipFile(path) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def parse_first_table(text):
    """Parse the first table in a French CSV file.

    Returns dates (numpy datetime64[D]), column names and values in percent.
    """
    lines = io.StringIO(text).read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(","))
    columns = [c.strip() for c in lines[start].split(",")[1:]]

    dates, rows = [], []
    for line in lines[start + 1:]:
        parts = line.split(",")
        key = parts[0].strip()
        if not (len(key) == 8 and key.isdigit()):
            break  # end of the first table
        dates.append(np.datetime64(f"{key[:4]}-{key[4:6]}-{key[6:]}"))
        rows.append([float(p) for p in parts[1:]])
    return np.array(dates), columns, np.array(rows)


def load_industry_returns(start="1990-01-01", end="2100-01-01"):
    """Daily log returns of the 10 value-weighted US industry portfolios from `start` to `end`."""
    text = download_french("10_Industry_Portfolios_daily_CSV")
    dates, columns, values = parse_first_table(text)
    keep = (dates >= np.datetime64(start)) & (dates <= np.datetime64(end))
    if np.any(values[keep] <= -99.99):
        raise ValueError("Missing values in the data")
    return dates[keep], columns, np.log1p(values[keep] / 100)
