# Project 7: lumbar lordosis angle from MRI

This repository holds the labels for Project 7. Annotators place 6 points per sagittal T2 MRI scan in 3D Slicer, and a script turns those points into the L1–S1 and L1–L5 lordosis angles. These angles are later used to train a CNN that predicts the angle directly from the image.

The scans and the reference documents are **not in git**. After cloning, add them yourself as described below.

## 1. Add the files git does not have

Put these folders in the repository root. All three are listed in `.gitignore`, so they stay on your computer and are never committed.

| Folder | What it holds | Where to get it |
|---|---|---|
| `AIMD_dataset_spine/` | the MRI dataset: 173 patient folders and `manifest.csv` | was sent by the professor |
| `docs/` | annotation guide PDF, project slides, 2 JPEGs with the dataset structure and the split of scans | the messenger chat |
| `practice/` | optional: your own practice annotations, kept out of git | create it yourself if you want it |

The dataset folder must look like this:

```
AIMD_dataset_spine/
  manifest.csv
  0__58/
    SAGITTAL/
      images_nii/0__58_image.nii.gz     ← the only file you open when annotating
      images/                           raw DICOM slices
      labels/                           segmentation mask: do not open
    AXIAL/                              do not open
  1__62/
  ...
```

To check it, run this from the repository root:

```bash
python3 -c "from pathlib import Path; print(len(list(Path('AIMD_dataset_spine').glob('*/SAGITTAL/images_nii/*_image.nii.gz'))), 'sagittal scans')"
```

It should print `169 sagittal scans`. Four patients have no sagittal series and are skipped: `3__006`, `90__0000B81B`, `204__000002AF`, `249__00006F5C`.

## 2. Install the tools

- **3D Slicer**: https://download.slicer.org, or on a Mac `brew install --cask slicer`. <- only for annotators
- **Python 3.9 or newer.** The scripts in `scripts/` use only the standard library, so nothing has to be installed with pip.

## 3. Set your local path in the Slicer helper
### only for annotators
`scripts/slicer_helper.py` runs inside the Slicer Python console and cannot find the project by itself. Open the file and change the `PROJECT = Path(...)` line near the top to the absolute path of your clone. Change the path in the `exec(open(...))` line of its docstring the same way, because that is the line you paste into Slicer:

```python
exec(open("/absolute/path/to/your/clone/scripts/slicer_helper.py").read())
```

Don't commit this change. It only applies to your computer.

## 4. Work in your own branch

- Each annotator has a branch, for example `01-labelling-annotator-b`, and a folder: `annotations/annotator_A/` or `annotations/annotator_B/`.
- **Blinding:** scans `6__00001C1C` → `49__0000CD1E` are read by both annotators independently. Don't open the other annotator's folder, branch or files in `main` until both of you have finished. `main` already contains B's readings in `annotations/annotator_B/`, so A must not open that folder or compute angles from it.
- `tracking.csv` already exists, so don't run `scripts/make_tracking.py` again. Change only your own rows (`reader` = your letter).

## What is in the repository

```
plans/PLAN_for_annotators.md      annotation plan: scan split, steps, how to annotate one scan
plans/PLAN_after_annotator_A.md   next stage: checks, reader agreement, final labels, training
tracking.csv                      one row per reading: scan, group, reader, status, reason
annotations/annotator_A/          A's readings  (<scan>.mrk.json)
annotations/annotator_B/          B's readings
annotations/consensus/            5 calibration scans read together
labels/                           angles.csv and other outputs of the scripts
scripts/compute_angles.py         points → labels/angles.csv
scripts/slicer_helper.py          open a scan, save the points and update tracking.csv from Slicer
scripts/make_tracking.py          created tracking.csv (run once, already done)
prompts/                          prompt for annotating with Claude Desktop + Computer Use
```

To compute the angles after annotating, run from the repository root:

```bash
python3 scripts/compute_angles.py
```
