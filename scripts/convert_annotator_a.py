"""Convert per-point Annotator A folders into single 6-point .mrk.json files.

Reads folders like:
    ../annotator_A/<scan>_image/F_8.mrk.json ... F_13.mrk.json

And writes standard 6-point Slicer Markups files:
    - Scans assigned to reader A in tracking.csv -> annotations/annotator_A/<scan>.mrk.json
    - Calibration scans (0__58 .. 5__00000D80)   -> practice/calibration_A/<scan>.mrk.json
      (kept in gitignored practice/ until the consensus session with Annotator B)

Usage (from the ai-in-imaging repo root):
    python3 scripts/convert_annotator_a.py --dry-run
    python3 scripts/convert_annotator_a.py
"""
import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = PROJECT.parent / "annotator_A"
TRACKING = PROJECT / "tracking.csv"
OUT_A = PROJECT / "annotations" / "annotator_A"
OUT_CAL = PROJECT / "practice" / "calibration_A"

POINT_LABELS = [
    "L1_sup_ant",
    "L1_sup_post",
    "L5_inf_ant",
    "L5_inf_post",
    "S1_sup_ant",
    "S1_sup_post",
]

sys.path.insert(0, str(PROJECT / "scripts"))
import compute_angles as ca  # noqa: E402


def natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def merge_folder(folder: Path):
    """Merge 1-point (or multi-point) .mrk.json files in `folder` into one 6-point dict."""
    files = sorted(folder.glob("*.mrk.json"), key=lambda p: natural_key(p.name))
    if not files:
        raise ValueError(f"No .mrk.json files found in {folder}")

    base = json.loads(files[0].read_text())
    base_markup = copy.deepcopy(base["markups"][0])
    coord_sys = base_markup.get("coordinateSystem", "LPS")

    merged_points = []
    for f in files:
        data = json.loads(f.read_text())
        m = data["markups"][0]
        if m.get("coordinateSystem", "LPS") != coord_sys:
            raise ValueError(f"Mixed coordinate systems in {folder}: {f.name}")
        for cp in m["controlPoints"]:
            if cp.get("positionStatus", "defined") == "defined":
                merged_points.append(copy.deepcopy(cp))

    if len(merged_points) != 6:
        raise ValueError(f"Expected 6 defined points in {folder}, got {len(merged_points)}")

    for i, (cp, label) in enumerate(zip(merged_points, POINT_LABELS), start=1):
        cp["id"] = str(i)
        cp["label"] = label

    base_markup["controlPoints"] = merged_points
    base_markup["lastUsedControlPointNumber"] = 6
    base["markups"] = [base_markup]
    return base


def validate_merged(data: dict):
    """Run the same geometric checks as compute_angles.py and return (L1_S1, L1_L5, warnings)."""
    m = data["markups"][0]
    pts = [c["position"] for c in m["controlPoints"]]
    if m.get("coordinateSystem", "LPS") == "RAS":
        pts = [[-x, -y, z] for x, y, z in pts]
    l1, l5, s1 = (ca.sub(pts[i + 1], pts[i]) for i in (0, 2, 4))
    axis = ca.sub(
        [(a + b) / 2 for a, b in zip(pts[4], pts[5])],
        [(a + b) / 2 for a, b in zip(pts[0], pts[1])],
    )
    n = ca.plane_normal((l1, l5, s1), axis)
    warnings = ca.checks(pts, n)
    ang_s1 = round(ca.signed_angle(l1, s1, n), 2)
    ang_l5 = round(ca.signed_angle(l1, l5, n), 2)
    if ang_s1 < 0 or ang_s1 > 80:
        warnings.append(f"L1-S1 angle {ang_s1} deg outside [0, 80]")
    return ang_s1, ang_l5, warnings


def load_tracking():
    with open(TRACKING, newline="") as f:
        rows = list(csv.DictReader(f))
    a_scans = {r["scan"] for r in rows if r["reader"] == "A"}
    cal_scans = {r["scan"] for r in rows if r["group"] == "calibration"}
    return rows, a_scans, cal_scans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="Source directory containing <scan>_image/ folders")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and print actions without writing files or tracking.csv")
    parser.add_argument("--no-update-tracking", action="store_true",
                        help="Do not update reader=A rows in tracking.csv")
    args = parser.parse_args()

    if not args.src.exists():
        sys.exit(f"Source directory not found: {args.src}")

    rows, a_scans, cal_scans = load_tracking()
    folders = sorted(
        [d for d in args.src.iterdir() if d.is_dir()],
        key=lambda p: natural_key(p.name),
    )

    converted_a = set()
    converted_cal = 0
    skipped = []
    warnings_total = 0

    for folder in folders:
        scan = folder.name.removesuffix("_image")
        if scan in a_scans:
            dest = OUT_A / f"{scan}.mrk.json"
            kind = "A"
        elif scan in cal_scans:
            dest = OUT_CAL / f"{scan}.mrk.json"
            kind = "calibration"
        else:
            skipped.append(folder.name)
            continue

        merged = merge_folder(folder)
        ang_s1, ang_l5, warnings = validate_merged(merged)
        if warnings:
            warnings_total += len(warnings)
            print(f"[WARN] {scan} ({kind}): " + "; ".join(warnings))

        if not args.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(merged, indent=4) + "\n")

        if kind == "A":
            converted_a.add(scan)
        else:
            converted_cal += 1

    if not args.dry_run and not args.no_update_tracking:
        for r in rows:
            if r["reader"] == "A" and r["scan"] in converted_a:
                r["status"] = "done"
                r["reason"] = ""
        with open(TRACKING, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    prefix = "[DRY RUN] " if args.dry_run else ""
    print(f"{prefix}Converted {len(converted_a)} Annotator A scans -> {OUT_A.relative_to(PROJECT)}")
    print(f"{prefix}Converted {converted_cal} calibration scans -> {OUT_CAL.relative_to(PROJECT)}")
    if skipped:
        print(f"{prefix}Skipped {len(skipped)} folders not assigned to A/calibration: {skipped}")
    print(f"{prefix}Total warnings: {warnings_total}")
    if not args.dry_run and not args.no_update_tracking:
        print(f"Updated {len(converted_a)} reader=A rows to 'done' in {TRACKING.name}")


if __name__ == "__main__":
    main()
