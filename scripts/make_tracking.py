"""Create tracking.csv: one row per reading (scan x reader).

Split of the scans that have a SAGITTAL series, in Finder (natural) order:
  calibration  first 5, read together      -> reader "consensus"
  double       next 40, read blind by A and B -> two rows per scan
  single       the rest: first half A, second half B

Run once from the project folder:  python scripts/make_tracking.py
It refuses to overwrite an existing tracking.csv (that would reset statuses).

Columns: scan, group, reader, status, reason
  status: todo | done | excluded   (reason is required for excluded)
"""
import csv
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "AIMD_dataset_spine"
OUT = PROJECT / "tracking.csv"
N_CALIBRATION, N_DOUBLE = 5, 40


def natural_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def main():
    if OUT.exists():
        sys.exit(f"{OUT.name} already exists, not overwriting.")

    patients = sorted((p.name for p in DATASET.iterdir() if p.is_dir()), key=natural_key)
    sag = [p for p in patients
           if (DATASET / p / "SAGITTAL" / "images_nii" / f"{p}_image.nii.gz").exists()]
    skipped = [p for p in patients if p not in sag]

    cal = sag[:N_CALIBRATION]
    dbl = sag[N_CALIBRATION:N_CALIBRATION + N_DOUBLE]
    rest = sag[N_CALIBRATION + N_DOUBLE:]
    half = (len(rest) + 1) // 2
    single_a, single_b = rest[:half], rest[half:]

    rows = [(s, "calibration", "consensus") for s in cal]
    for s in dbl:
        rows += [(s, "double", "A"), (s, "double", "B")]
    rows += [(s, "single", "A") for s in single_a]
    rows += [(s, "single", "B") for s in single_b]

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "group", "reader", "status", "reason"])
        w.writerows([s, g, r, "todo", ""] for s, g, r in rows)

    print(f"{len(patients)} patients, {len(sag)} with SAGITTAL")
    print(f"skipped (no SAGITTAL): {', '.join(skipped)}")
    for name, part in (("calibration", cal), ("double", dbl), ("single A", single_a), ("single B", single_b)):
        print(f"{name:12} {len(part):3}  {part[0]} -> {part[-1]}")
    print(f"-> {OUT.name}: {len(rows)} readings")


if __name__ == "__main__":
    main()
