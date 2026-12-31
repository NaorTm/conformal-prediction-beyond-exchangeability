"""Optional rebuild of the bundled ELEC2 subset from OpenML file 2419."""
from pathlib import Path
import csv
import sys


def prepare(source, dest):
    with Path(source).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip().lower() == "@data":
                break
        rows = [row for row in csv.reader(stream) if row and not row[0].startswith("%")]
    if len(rows) != 45312 or any(len(row) != 9 for row in rows):
        raise ValueError("Expected electricity-normalized.arff, OpenML 151, file 2419.")
    rows = rows[17760:]
    low, high = float(rows[17][2]), float(rows[24][2])
    kept = [r[3:8] for r in rows if low < float(r[2]) < high]
    if len(kept) != 3444:
        raise ValueError("Unexpected half-hour periods.")
    with Path(dest).open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"])
        writer.writerows(kept)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python prepare_electricity.py PATH_TO_electricity-normalized.arff")
    prepare(sys.argv[1], Path(__file__).with_name("electricity.csv"))
