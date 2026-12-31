"""Rebuild the chronological UCI Bike Sharing subset from the downloaded archive."""
import csv
from datetime import date, timedelta
from io import TextIOWrapper
from pathlib import Path
import sys
from zipfile import ZipFile


def prepare(path, dest):
    # Read just the named CSV. No archive members are extracted.
    with ZipFile(path) as source, source.open("day.csv") as raw:
        rows = list(csv.DictReader(TextIOWrapper(raw, encoding="utf8")))
    if len(rows) != 731:
        raise ValueError("Expected two full calendar years, 2011 and 2012.")
    for i, row in enumerate(rows):
        if date.fromisoformat(row["dteday"]) != date(2011, 1, 1) + timedelta(days=i):
            raise ValueError("Dates must be unique, complete and in order.")
    fields = ("dteday", "temp", "hum", "windspeed", "cnt")
    with Path(dest).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([row[k] for k in fields])


if __name__ == "__main__":
    prepare(sys.argv[1], Path(__file__).with_name("bikes.csv"))
