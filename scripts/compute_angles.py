"""Lumbar lordosis angles from the 6-point annotations.

Run from the project folder:  python scripts/compute_angles.py
Reads   annotations/*/<scan>.mrk.json   (annotator_A, annotator_B, consensus)
Writes  labels/angles.csv               scan, annotator, L1_S1, L1_L5

Points, in this order (see the annotation guide):
  1 L1 upper endplate, front   2 L1 upper endplate, back
  3 L5 lower endplate, front   4 L5 lower endplate, back
  5 S1 upper endplate, front   6 S1 upper endplate, back

Positive = lordosis, negative = kyphosis.

Change from the guide's version: the guide measures each endplate's tilt
in the world y-z plane. Here the angle between endplates is measured in the
plane the points lie in (the sagittal slice), so slices tilted relative to
the scanner axes (up to 13.7 deg in this dataset) give the true angle. For a
slice that is exactly sagittal both versions give the same number.
"""
import csv
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ANNOTATIONS = PROJECT / "annotations"
OUT = PROJECT / "labels" / "angles.csv"


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a):
    n = math.sqrt(dot(a, a))
    return [x / n for x in a]


def load_points(path):
    """6 points in LPS (x = left, y = posterior, z = superior), in mm."""
    m = json.loads(path.read_text())["markups"][0]
    pts = [c["position"] for c in m["controlPoints"]
           if c.get("positionStatus", "defined") == "defined"]
    if m.get("coordinateSystem", "LPS") == "RAS":
        pts = [[-x, -y, z] for x, y, z in pts]
    return pts


def plane_normal(endplates, axis):
    """Normal of the plane holding the endplates and the spine axis, towards +left."""
    total = [0.0, 0.0, 0.0]
    for e in endplates:
        c = cross(e, axis)
        if c[0] < 0:
            c = [-v for v in c]
        total = [t + v for t, v in zip(total, c)]
    return unit(total)


def signed_angle(upper, lower, n):
    """Angle from `upper` to `lower` in the plane with normal n, in degrees."""
    u = sub(upper, [dot(upper, n) * v for v in n])
    w = sub(lower, [dot(lower, n) * v for v in n])
    return math.degrees(math.atan2(dot(cross(u, w), n), dot(u, w)))


def checks(p, n):
    warn = []
    side = [dot(q, n) for q in p]
    if max(side) - min(side) > 3:
        warn.append(f"points are {max(side) - min(side):.1f} mm apart left-right: not on one slice?")
    for i, level in ((0, "L1"), (2, "L5"), (4, "S1")):
        if p[i + 1][1] <= p[i][1]:
            warn.append(f"{level}: front point is behind back point (swapped?)")
    mid_z = [(p[i][2] + p[i + 1][2]) / 2 for i in (0, 2, 4)]
    if not mid_z[0] > mid_z[1] > mid_z[2]:
        warn.append("levels out of order (expected L1 above L5 above S1)")
    return warn


def main():
    rows = []
    for f in sorted(ANNOTATIONS.glob("*/*.mrk.json")):
        p = load_points(f)
        if len(p) != 6:
            print(f"Skipped, needs 6 points (has {len(p)}): {f.relative_to(PROJECT)}")
            continue
        l1, l5, s1 = (sub(p[i + 1], p[i]) for i in (0, 2, 4))  # front -> back
        axis = sub([(a + b) / 2 for a, b in zip(p[4], p[5])], [(a + b) / 2 for a, b in zip(p[0], p[1])])
        n = plane_normal((l1, l5, s1), axis)
        scan = f.name.replace(".mrk.json", "")
        for w in checks(p, n):
            print(f"Check {f.parent.name}/{scan}: {w}")
        rows.append([scan, f.parent.name,
                     round(signed_angle(l1, s1, n), 2), round(signed_angle(l1, l5, n), 2)])

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["scan", "annotator", "L1_S1", "L1_L5"])
        w.writerows(rows)
    print(f"{len(rows)} annotations -> {OUT.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
