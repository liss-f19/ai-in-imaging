"""Build the final training labels from the annotation JSON files.

Run from the project folder, once A has finished:  python3 scripts/make_labels.py
Before that, to build labels from what is ready:   python3 scripts/make_labels.py --partial

Reads   tracking.csv, annotations/*/<scan>.mrk.json, image headers in AIMD_dataset_spine/
Writes  labels/labels_final.csv   one row per scan (rebuilt from scratch every time)
        labels/splits.csv         new scans are added to folds 1-5; existing rows,
                                  including the test set, never change

Rules:
  - read by A and B: label = mean of the two angles, source = mean
  - read by one reader or in consensus: that angle, source = A, B or consensus
  - excluded by any reader: excluded = True, with the reason
  - not annotated yet: empty label, the training code skips the scan
  - A and B chose different slices: slice_index is B's slice
Nothing is written if any file is missing or broken. Annotations are never changed.
Standard library only.
"""
import argparse
import csv
import gzip
import json
import random
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_angles as ca  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
TRACKING = PROJECT / "tracking.csv"
LABELS = PROJECT / "labels" / "labels_final.csv"
SPLITS = PROJECT / "labels" / "splits.csv"
FOLDERS = {"A": "annotator_A", "B": "annotator_B", "consensus": "consensus"}
POINTS = ["L1_sup_ant", "L1_sup_post", "L5_inf_ant", "L5_inf_post", "S1_sup_ant", "S1_sup_post"]
DUPLICATES = {"22__000041E8": "21__000041C7"}  # same image: drop the first, keep the second
FOLDS = ["1", "2", "3", "4", "5"]
REVIEW_DEG = 5
SEED = 42


def scan_number(scan):
    return int(scan.split("__")[0])


def image_path(scan):
    return f"AIMD_dataset_spine/{scan}/SAGITTAL/images_nii/{scan}_image.nii.gz"


def annotation_path(reader, scan):
    return PROJECT / "annotations" / FOLDERS[reader] / f"{scan}.mrk.json"


def slice_numbers(scan, points):
    """0-based slice (third NIfTI axis) of every LPS point, from the image header."""
    with gzip.open(PROJECT / image_path(scan)) as f:
        h = f.read(348)
    if struct.unpack("<i", h[:4])[0] != 348 or struct.unpack("<h", h[254:256])[0] <= 0:
        raise ValueError("unexpected NIfTI header (no sform)")
    n_slices = struct.unpack("<8h", h[40:56])[3]
    m = [struct.unpack("<4f", h[i:i + 16]) for i in (280, 296, 312)]
    col = [[row[c] for row in m] for c in range(4)]
    normal = ca.cross(col[0], col[1])
    ks = [ca.dot(ca.sub([-x, -y, z], col[3]), normal) / ca.dot(col[2], normal) for x, y, z in points]
    if min(ks) < -0.5 or max(ks) > n_slices - 0.5:
        raise ValueError("points are outside the image: wrong scan or coordinate system?")
    return ks


def read_annotation(reader, scan):
    """(L1_S1, L1_L5, slice_index, warnings) for one reading."""
    path = annotation_path(reader, scan)
    names = [c.get("label") for c in json.loads(path.read_text())["markups"][0]["controlPoints"]]
    p = ca.load_points(path)
    if len(p) != 6:
        raise ValueError(f"needs 6 points, has {len(p)}")
    if names != POINTS:
        raise ValueError(f"wrong point labels or order: {names}")
    l1, l5, s1 = (ca.sub(p[i + 1], p[i]) for i in (0, 2, 4))
    axis = ca.sub([(a + b) / 2 for a, b in zip(p[4], p[5])], [(a + b) / 2 for a, b in zip(p[0], p[1])])
    n = ca.plane_normal((l1, l5, s1), axis)
    ks = slice_numbers(scan, p)
    warn = ca.checks(p, n)
    angle = ca.signed_angle(l1, s1, n)
    if not 0 <= angle <= 80:
        warn.append(f"L1-S1 = {angle:.1f} deg, outside 0-80")
    return angle, ca.signed_angle(l1, l5, n), round(sum(ks) / 6), warn


def build_labels(readings):
    """Rows of labels_final.csv plus lists of errors and notes."""
    table, errors, notes = [], [], []
    for scan in sorted(readings, key=scan_number):
        status = readings[scan]
        row = dict(scan=scan, image_path=image_path(scan), slice_index="", L1_S1="", L1_L5="",
                   source="", excluded="False", reason="")
        table.append(row)
        values = {}
        for reader, r in status.items():
            exists = annotation_path(reader, scan).exists()
            if (r["status"] == "done") != exists:
                errors.append(f"{scan} / {reader}: status is {r['status']}, "
                              f"but the file {'exists' if exists else 'is missing'}")
            elif exists:
                try:
                    *values[reader], warn = read_annotation(reader, scan)
                    notes += [f"Check {scan} / {reader}: {w}" for w in warn]
                except (ValueError, KeyError, IndexError, OSError) as e:
                    errors.append(f"{scan} / {reader}: {e}")

        excluded = [r["reason"] for r in status.values() if r["status"] == "excluded"]
        if excluded:
            row.update(excluded="True", reason="; ".join(dict.fromkeys(excluded)))
            if len(excluded) < len(status):
                notes.append(f"Check {scan}: only one reader excluded it")
        elif len(values) < len(status):
            row["reason"] = "not annotated yet"
        else:
            v = list(values.values())
            row.update(L1_S1=f"{sum(x[0] for x in v) / len(v):.2f}",
                       L1_L5=f"{sum(x[1] for x in v) / len(v):.2f}",
                       slice_index=values["B"][2] if "B" in values else v[0][2],
                       source="mean" if len(v) == 2 else next(iter(values)))
            if len(v) == 2 and abs(v[0][0] - v[1][0]) > REVIEW_DEG:
                notes.append(f"Review {scan}: A and B differ by {abs(v[0][0] - v[1][0]):.1f} deg, mean used")
            if scan in DUPLICATES:
                row.update(excluded="True", reason=f"duplicate image of {DUPLICATES[scan]}")
    return table, errors, notes


def extend_splits(usable, splits):
    """Give scans without a fold one of folds 1-5, balanced by source, angle and fold size."""
    rng = random.Random(SEED)
    size = Counter(splits[r["scan"]] for r in usable if r["scan"] in splits)
    groups = defaultdict(list)
    for r in usable:
        if r["scan"] not in splits:
            groups[r["source"]].append(r)
    added = {}
    for source in sorted(groups):
        g = sorted(groups[source], key=lambda r: float(r["L1_S1"]))
        for i in range(0, len(g), len(FOLDS)):
            block = g[i:i + len(FOLDS)]
            rng.shuffle(block)
            # every fold gets at most one scan of a block, the smallest folds first
            for r, fold in zip(block, sorted(FOLDS, key=lambda f: (size[f], rng.random()))):
                added[r["scan"]] = fold
                size[fold] += 1
    return added


def write_csv(path, fields, rows):
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Build labels_final.csv and extend splits.csv.")
    parser.add_argument("--partial", action="store_true", help="run even if A still has todo scans")
    args = parser.parse_args()

    with open(TRACKING, newline="") as f:
        rows = list(csv.DictReader(f))
    todo = defaultdict(list)
    readings = defaultdict(dict)
    for r in rows:
        readings[r["scan"]][r["reader"]] = r
        if r["status"] == "todo":
            todo[r["reader"]].append(r["scan"])
    if todo["A"] and not args.partial:
        sys.exit(f"A still has {len(todo['A'])} todo scans in tracking.csv. Nothing written.\n"
                 "To build labels from what is ready, add --partial.")
    if not SPLITS.exists():
        sys.exit("labels/splits.csv not found: it holds the fixed test set. Nothing written.")

    table, errors, notes = build_labels(readings)
    for reader, folder in FOLDERS.items():
        for f in sorted((PROJECT / "annotations" / folder).glob("*.mrk.json")):
            scan = f.name.replace(".mrk.json", "")
            if reader not in readings.get(scan, {}):
                errors.append(f"{scan} / {reader}: file has no row in tracking.csv")
    if errors:
        sys.exit("Nothing written, fix these first:\n  " + "\n  ".join(errors))

    with open(SPLITS, newline="") as f:
        splits = {r["scan"]: r["fold"] for r in csv.DictReader(f)}
    usable = [r for r in table if r["L1_S1"] and r["excluded"] == "False"]
    added = extend_splits(usable, splits)
    splits.update(added)

    write_csv(LABELS, list(table[0]), table)
    write_csv(SPLITS, ["scan", "fold"],
              [dict(scan=s, fold=splits[s]) for s in sorted(splits, key=scan_number)])

    for line in notes:
        print(line)
    for reader, scans in todo.items():
        if scans:
            print(f"Still todo, {reader}: {len(scans)}" + (f" ({', '.join(scans)})" if len(scans) < 10 else ""))
    print(f"{len(usable)} usable scans of {len(table)}, by source: {dict(Counter(r['source'] for r in usable))}")
    print(f"Excluded: {sum(r['excluded'] == 'True' for r in table)}. Added to folds: {len(added)}")
    print(f"Split sizes: {dict(sorted(Counter(splits[r['scan']] for r in usable).items()))}")
    print(f"-> {LABELS.relative_to(PROJECT)}, {SPLITS.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
