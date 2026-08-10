# PCOS Follicle Detection — Post-Processing Pipeline

Post-processing pipeline for a YOLOv8 follicle-detection model applied to
transvaginal ultrasound (TVUS) images, used to derive follicle count,
size, and shape distributions. Companion code for the accompanying
manuscript (citation to be added on acceptance).

## What this does

1. Runs a trained YOLOv8 detector over a folder of ultrasound images.
2. For each detected follicle, estimates area and equivalent diameter
   using an ellipse fit to the detection's bounding box (a closer
   approximation of a round/oval follicle than raw bounding-box area,
   which overestimates by ~27% on average).
3. Calibrates pixel measurements to millimeters using per-image DICOM
   metadata where available (`PixelSpacing` or
   `SequenceOfUltrasoundRegions`), falling back to a documented constant
   only when DICOM data is absent — and flags any image where that
   fallback's assumed acquisition matrix size doesn't match the image's
   actual size, since spacing does not transfer across matrix sizes.
4. Logs a `run_manifest.json` for every run recording the exact model
   weights, image folder, and image count used, so results are always
   traceable back to a specific dataset snapshot.
5. Optionally compares two groups (e.g. PCOS vs. non-PCOS) on follicle
   count, area, diameter, and aspect ratio, reporting medians with
   bootstrap confidence intervals, Mann-Whitney U, rank-biserial effect
   size, and Benjamini-Hochberg FDR-corrected p-values across outcomes.

## Files

| File | Purpose |
|---|---|
| `follicle_postprocessing.py` | Main pipeline: detection → calibration → measurement → per-image summary |
| `group_comparison.py` | Statistical comparison between two labeled groups, given the summary output and a group-label file |
| `requirements.txt` | Pinned dependency versions |

## Usage

```bash
pip install -r requirements.txt

python follicle_postprocessing.py \
    --weights /path/to/best.pt \
    --images /path/to/images_dir \
    --dicom-dir /path/to/matching_dicoms \
    --fallback-pixel-spacing-mm 0.2 \
    --fallback-matrix-size 512 \
    --out results/
```

`--dicom-dir` is optional. If omitted, or if a given image has no
matching DICOM file, the pipeline falls back to
`--fallback-pixel-spacing-mm` and logs how many images used the
fallback versus real per-image calibration.

This produces, inside `--out`:
- `run_manifest.json` — exact weights, image folder, and image list used
- `follicle_detections.csv` — one row per detected follicle
- `follicle_summary_per_image.xlsx` — one row per image (count, mean
  diameter, total area, mean aspect ratio)

To compare two groups (e.g. PCOS vs. non-PCOS) on the summary output:

```bash
python group_comparison.py \
    --summary results/follicle_summary_per_image.xlsx \
    --labels group_labels.csv \
    --out results/group_comparison.xlsx
```

`group_labels.csv` needs two columns: `image` (matching filenames in
the summary) and `group` (values matching `GROUP_A`/`GROUP_B` constants
at the top of the script, default `"PCOS"`/`"control"`).

## A note on calibration

If your dataset has no DICOM metadata and mixed image resolutions,
check the pipeline's calibration-source log line before trusting any
mm-based output. Applying a single fallback constant across images of
different acquisition matrix sizes can produce physically implausible
measurements — this happened during development of this pipeline (some
follicle diameters exceeded 100 mm), which is why the matrix-size
mismatch warning exists. If most of your images hit that warning,
report results in pixel units instead of forcing an mm conversion.

## Limitations

- Ellipse-fit area is still derived from the detection bounding box,
  not a true segmentation boundary. If segmentation masks are
  available (e.g. via a YOLOv8-seg variant), true area should be
  computed as `mask.sum() * (pixel_spacing_mm ** 2)` instead — see the
  note in `follicle_postprocessing.py`.
- No clinical expert validation of detections or measurements is
  performed by this pipeline; see the manuscript's Limitations section.

## License

[Add a license, e.g. MIT — none currently specified.]
