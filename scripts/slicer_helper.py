"""Helper for annotating in 3D Slicer. Run inside Slicer's Python console.

Load once per Slicer session (View -> Python Console, paste, Enter):
    exec(open("/Users/VWIIY/Code/personal/ai in imaging/project/scripts/slicer_helper.py").read())

Then for each scan:
    start("0__58")          open the scan, sagittal view aligned to the scan's
                            own slices, middle slice, place mode for 6 points
    save("annotator_B")     save annotations/annotator_B/0__58.mrk.json,
                            mark it done in tracking.csv, print the angle
    save("consensus")       same, for the calibration scans read together
    save("practice")        practice/0__58.mrk.json, tracking.csv untouched

Points, in this order:
    1 L1 upper front   2 L1 upper back
    3 L5 lower front   4 L5 lower back
    5 S1 upper front   6 S1 upper back
"""
import csv
import sys
from pathlib import Path

import slicer
import vtk

PROJECT = Path("/Users/VWIIY/Code/personal/ai in imaging/project")
DATASET = PROJECT / "AIMD_dataset_spine"
POINT_LABELS = ["L1_sup_ant", "L1_sup_post", "L5_inf_ant", "L5_inf_post", "S1_sup_ant", "S1_sup_post"]
READERS = {"annotator_A": "A", "annotator_B": "B", "consensus": "consensus"}

sys.path.insert(0, str(PROJECT / "scripts"))
import compute_angles as ca  # noqa: E402

_state = {"scan": None, "points": None, "saved": True}


def start(scan, force=False):
    """Close the scene, open `scan` and get ready to place 6 points."""
    pl = _state["points"]
    if not force and not _state["saved"] and pl is not None and pl.GetNumberOfControlPoints() > 0:
        print(f"{_state['scan']} has unsaved points. save(...) first, or start('{scan}', force=True).")
        return
    path = DATASET / scan / "SAGITTAL" / "images_nii" / f"{scan}_image.nii.gz"
    if not path.exists():
        print(f"Not found: {path}")
        return

    slicer.mrmlScene.Clear(0)
    vol = slicer.util.loadVolume(str(path))

    lm = slicer.app.layoutManager()
    if lm:
        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpYellowSliceView)
        widget = lm.sliceWidget("Yellow")
        node, logic = widget.mrmlSliceNode(), widget.sliceLogic()
        node.SetOrientationToSagittal()
        node.RotateToVolumePlane(vol)  # show the scanner's own slices, no oblique blur
        logic.FitSliceToAll()
        b = [0.0] * 6
        vol.GetRASBounds(b)
        node.JumpSliceByCentering((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2)
        logic.SnapSliceOffsetToIJK()

    pl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", scan)
    pl.SetMaximumNumberOfControlPoints(6)
    sel = slicer.app.applicationLogic().GetSelectionNode()
    sel.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
    sel.SetActivePlaceNodeID(pl.GetID())
    inode = slicer.app.applicationLogic().GetInteractionNode()
    inode.SetPlaceModePersistence(1)
    inode.SetCurrentInteractionMode(inode.Place)

    _state.update(scan=scan, points=pl, saved=False)
    n = vol.GetImageData().GetDimensions()[2]
    print(f"{scan}: {n} slices, showing the middle one. Scroll to the best midline slice, "
          f"then click the 6 points in order.")


def save(where):
    """Save the current points. where: annotator_A, annotator_B, consensus or practice."""
    scan, pl = _state["scan"], _state["points"]
    if pl is None:
        print("Nothing to save: run start('<scan>') first.")
        return
    if where not in READERS and where != "practice":
        print("where must be one of: annotator_A, annotator_B, consensus, practice")
        return
    n = pl.GetNumberOfControlPoints()
    if n != 6:
        print(f"Need 6 points, have {n}. Nothing saved.")
        return
    for i, label in enumerate(POINT_LABELS):
        pl.SetNthControlPointLabel(i, label)

    folder = PROJECT / "practice" if where == "practice" else PROJECT / "annotations" / where
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{scan}.mrk.json"
    if not slicer.util.saveNode(pl, str(out)):
        print(f"Saving failed: {out}")
        return
    _state["saved"] = True
    slicer.app.applicationLogic().GetInteractionNode().SetCurrentInteractionMode(
        slicer.vtkMRMLInteractionNode.ViewTransform)

    p = ca.load_points(out)
    l1, l5, s1 = (ca.sub(p[i + 1], p[i]) for i in (0, 2, 4))
    axis = ca.sub([(a + b) / 2 for a, b in zip(p[4], p[5])], [(a + b) / 2 for a, b in zip(p[0], p[1])])
    normal = ca.plane_normal((l1, l5, s1), axis)
    print(f"Saved {out.relative_to(PROJECT)}")
    print(f"L1-S1 = {ca.signed_angle(l1, s1, normal):.1f} deg, L1-L5 = {ca.signed_angle(l1, l5, normal):.1f} deg")
    for w in ca.checks(p, normal):
        print("Check:", w)

    if where in READERS:
        _mark_done(scan, READERS[where])


def _mark_done(scan, reader):
    path = PROJECT / "tracking.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    hit = [r for r in rows if r["scan"] == scan and r["reader"] == reader]
    if not hit:
        print(f"Note: tracking.csv has no row for {scan} / reader {reader}. Is this your scan?")
        return
    for r in hit:
        r["status"] = "done"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"tracking.csv: {scan} / {reader} -> done")


def exclude(scan, where, reason):
    """Mark a scan excluded in tracking.csv, e.g. exclude('7__224', 'annotator_B', 'L1 out of view')."""
    path = PROJECT / "tracking.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    hit = [r for r in rows if r["scan"] == scan and r["reader"] == READERS.get(where)]
    if not hit:
        print(f"No row for {scan} / {where}.")
        return
    for r in hit:
        r["status"], r["reason"] = "excluded", reason
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    _state["saved"] = True
    print(f"tracking.csv: {scan} / {READERS[where]} -> excluded ({reason})")


print("Helper loaded. Next: start('0__58')")
