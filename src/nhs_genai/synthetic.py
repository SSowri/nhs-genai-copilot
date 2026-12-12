"""Generate synthetic operational data for a fictional NHS trust.

Everything here is made up with a fixed random seed, so the files are
reproducible and contain no real patient or trust data.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
START = date(2026, 11, 1)
DAYS = 30

# ward name -> (bed base, typical occupancy)
WARDS = {
    "Ward 1": (28, 0.90),
    "Ward 2": (30, 0.88),
    "Ward 3": (24, 0.93),
    "Ward 5": (32, 0.86),
    "Ward 7": (30, 0.95),
    "Ward 9": (26, 0.91),
    "Ward 10": (28, 0.89),
    "Ward 12": (20, 0.60),  # escalation ward
}


def generate(out_dir: Path) -> tuple[Path, Path]:
    """Write bed_state.csv and ed_attendances.csv into out_dir."""
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    bed_path = out_dir / "bed_state.csv"
    with bed_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "ward", "total_beds", "closed_beds", "occupied_beds"])
        for d in range(DAYS):
            day = START + timedelta(days=d)
            winter_push = 0.02 * (d / DAYS)  # pressure rises through the month
            for ward, (beds, base) in WARDS.items():
                closed = 0
                if ward == "Ward 3" and 9 <= d <= 12:  # synthetic norovirus bay closure
                    closed = 4
                open_beds = beds - closed
                occ_rate = min(1.0, max(0.5, rng.gauss(base + winter_push, 0.03)))
                occupied = min(open_beds, round(open_beds * occ_rate))
                w.writerow([day.isoformat(), ward, beds, closed, occupied])

    ed_path = out_dir / "ed_attendances.csv"
    with ed_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "attendances", "breaches_4h", "dta_waits_over_12h"])
        for d in range(DAYS):
            day = START + timedelta(days=d)
            weekend = day.weekday() >= 5
            attendances = int(rng.gauss(310 if weekend else 345, 18))
            breach_rate = min(0.45, max(0.12, rng.gauss(0.24 + 0.002 * d, 0.03)))
            breaches = round(attendances * breach_rate)
            waits = max(0, int(rng.gauss(2 + d / 10, 1.5)))
            w.writerow([day.isoformat(), attendances, breaches, waits])

    return bed_path, ed_path


if __name__ == "__main__":  # pragma: no cover
    print(generate(Path(__file__).resolve().parents[2] / "data" / "structured"))
