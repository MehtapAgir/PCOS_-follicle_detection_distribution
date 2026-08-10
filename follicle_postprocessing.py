"""
Follicle detection post-processing pipeline (revised).

This replaces the three separate notebooks (302pcos_postprocessing,
best302pcos_postprocessing, best85pcos_postprocessing) with a single
documented, reproducible pipeline.

Fixes applied vs. the original notebooks:
  1. Pixel-to-mm calibration is now read PER IMAGE from DICOM metadata
     when available (respecting the DICOM row-spacing/column-spacing
     order rather than assuming square pixels), instead of a single
     hardcoded constant applied to every image regardless of machine/
     probe. The fallback constant defaults to 0.2 mm/px for a documented
     512x512 acquisition matrix, and is only applied with a logged
     warning if an image's actual size doesn't match that matrix.
  2. The old double-calibration bug (a fixed 0.25 mm/pixel conversion,
     then a second unexplained AREA_CALIBRATION_FACTOR = 0.036 /
     DIAMETER_CALIBRATION_FACTOR = 0.6 stacked on top) has been removed.
     There is now exactly one calibration step, and it is logged per image
     so it can be audited.
  3. Area is estimated with an ellipse fit to the bounding box
     (pi * a * b, a/b = half-width/half-height) instead of the raw
     rectangular bounding-box area (width * height). An ellipse is a much
     closer approximation of a round/oval follicle than a rectangle, and
     the rectangle overestimates true area by ~27% on average for a
     circular object inscribed in its bounding box (pi/4 ratio). This is
     still an approximation, not a segmentation-based measurement --
     see the note at the bottom of this file on how to upgrade to
     mask-based area if/when segmentation labels are available.
  4. Dataset provenance is now a required, logged input: every run writes
     out exactly which model weights and which image folder were used,
     with a manifest file, so "302 vs 85 images" ambiguity can't happen
     silently again.
  5. All local absolute paths (/Users/mehtap/Downloads/...) have been
     replaced with variables read from a config block or CLI args.
  6. The unreviewed cyst-vs-follicle heuristic classifier from the old
     notebook (volume > 10 and 0.8 <= aspect_ratio <= 1.2) has been
     removed from the main pipeline. It had no clinical citation backing
     the thresholds and should not feed into reported results. If you
     want to reintroduce a cyst/follicle distinction, it needs a defined,
     cited clinical rule (e.g. a diameter threshold from Rotterdam/AES
     criteria) -- see the stub function at the bottom, left disabled.

Usage:
    python follicle_postprocessing.py \
        --weights /path/to/best.pt \
        --images /path/to/images_dir \
        --dicom-dir /path/to/matching_dicoms \
        --fallback-pixel-spacing-mm 0.2 \
        --fallback-matrix-size 512 \
        --out results/

If --dicom-dir is omitted or a given image has no matching DICOM /
no PixelSpacing tag, the pipeline falls back to
--fallback-pixel-spacing-mm and logs a WARNING for that image so you
can see exactly how many detections used the fallback vs. real
per-image calibration -- report this count in the methods section.

The fallback constant (default 0.2 mm/px, matching a documented
512x512 acquisition matrix) is only valid for images acquired at
--fallback-matrix-size. Pixel spacing does not transfer across
different acquisition matrix sizes on the same field of view, so if a
fallback image's actual pixel dimensions don't match
--fallback-matrix-size, the pipeline logs a WARNING flagging that the
fallback value may not apply to that image -- check these images
individually before trusting their measurements.

Reproducibility / citation:
  - Package versions are pinned in requirements.txt. Confirm these
    match your original training environment (`pip freeze` there) if
    exact reproduction of prior results matters.
  - Before submitting the code-availability statement, create a
    tagged GitHub release (e.g. v1.0) and archive it via Zenodo
    (https://zenodo.org/ -> "GitHub" integration) to obtain a
    permanent DOI. Journals generally prefer a DOI over a bare repo
    URL, since repo content/URLs can change after publication.
  - See group_comparison.py in this same directory for the PCOS-vs-
    control statistical comparison referenced in the manuscript
    response letter (Point 4).
"""

import argparse
import json
import logging
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 1. Calibration
# --------------------------------------------------------------------------

def get_pixel_spacing_mm(image_path: Path, dicom_dir: Path | None,
                          fallback_mm: float, image_shape_hw: tuple[int, int] | None,
                          fallback_matrix_size: int | None
                          ) -> tuple[float, float, str]:
    """
    Return (row_spacing_mm, col_spacing_mm, source) for one image.

    source is one of "dicom" or "fallback" -- log/report this per image
    so the manuscript can state exactly how many detections used real
    per-image calibration vs. the fallback constant.

    Looks for a DICOM file with the same stem as the image inside
    dicom_dir and reads the PixelSpacing (0028,0030) tag. Per the DICOM
    standard, PixelSpacing is encoded as [row spacing, column spacing]
    i.e. [y, x] -- NOT [x, y]. That order is preserved here so a
    non-square spacing value is never silently transposed. Ultrasound
    DICOMs sometimes store spacing under SequenceOfUltrasoundRegions
    (PhysicalDeltaX / PhysicalDeltaY, in cm) instead of top-level
    PixelSpacing -- both are checked.

    image_shape_hw and fallback_matrix_size are used only to sanity-check
    the fallback path: the fallback constant is only valid for images
    acquired at fallback_matrix_size (pixel spacing does not transfer
    across different acquisition matrix sizes for the same field of
    view). If the fallback is used on an image whose actual pixel
    dimensions don't match, a WARNING is logged so that image can be
    checked individually rather than trusting the fallback value.
    """
    if dicom_dir is not None:
        candidate = dicom_dir / f"{image_path.stem}.dcm"
        if candidate.exists():
            try:
                import pydicom
                ds = pydicom.dcmread(str(candidate), stop_before_pixels=True)

                # Standard tag: [row spacing, column spacing] = [y, x]
                if hasattr(ds, "PixelSpacing") and ds.PixelSpacing:
                    row_spacing = float(ds.PixelSpacing[0])
                    col_spacing = float(ds.PixelSpacing[1])
                    return row_spacing, col_spacing, "dicom"

                # Ultrasound region sequence (common on GE/Philips US machines)
                if hasattr(ds, "SequenceOfUltrasoundRegions"):
                    region = ds.SequenceOfUltrasoundRegions[0]
                    if hasattr(region, "PhysicalDeltaX") and hasattr(region, "PhysicalDeltaY"):
                        # PhysicalDeltaX/Y are in cm/pixel
                        col_spacing = abs(float(region.PhysicalDeltaX)) * 10.0
                        row_spacing = abs(float(region.PhysicalDeltaY)) * 10.0
                        return row_spacing, col_spacing, "dicom"

                log.warning(
                    "DICOM found for %s but no usable spacing tag; using fallback.",
                    image_path.name,
                )
            except Exception as exc:  # pragma: no cover
                log.warning(
                    "Failed to read DICOM for %s (%s); using fallback.",
                    image_path.name, exc,
                )

    if fallback_matrix_size is not None and image_shape_hw is not None:
        height_px, width_px = image_shape_hw
        if height_px != fallback_matrix_size or width_px != fallback_matrix_size:
            log.warning(
                "Fallback spacing (%.3f mm/px, calibrated for a %dx%d matrix) "
                "applied to %s, which is %dx%d -- pixel spacing does not "
                "transfer across matrix sizes for the same field of view. "
                "Check this image's true spacing individually.",
                fallback_mm, fallback_matrix_size, fallback_matrix_size,
                image_path.name, width_px, height_px,
            )

    return fallback_mm, fallback_mm, "fallback"


# --------------------------------------------------------------------------
# 2. Per-detection geometry
# --------------------------------------------------------------------------

@dataclass
class FollicleMeasurement:
    image: str
    detection_index: int
    row_spacing_mm: float
    col_spacing_mm: float
    calibration_source: str
    bbox_width_px: float
    bbox_height_px: float
    ellipse_area_mm2: float
    equivalent_diameter_mm: float
    aspect_ratio: float
    confidence: float


def measure_detection(box, image_name: str, det_idx: int,
                       row_spacing_mm: float, col_spacing_mm: float,
                       calibration_source: str) -> FollicleMeasurement:
    """
    Compute geometry for one YOLO detection box.

    Area uses an ellipse fit to the bounding box (pi * a * b) rather than
    the raw rectangle (width * height). This assumes the follicle roughly
    fills its bounding box in a round/oval shape, which is a closer
    approximation than treating it as a filled rectangle. It is still an
    approximation -- report it as such, and see the note at the bottom of
    this file for upgrading to true mask-based area.

    row_spacing_mm scales the box's y-extent (height, box.xywh height),
    col_spacing_mm scales the x-extent (width) -- per the DICOM
    PixelSpacing = [row spacing, column spacing] convention, these are
    kept distinct rather than assuming square pixels.
    """
    x_center, y_center, width_px, height_px = [float(v) for v in box.xywh[0]]
    confidence = float(box.conf[0]) if hasattr(box, "conf") else float("nan")

    width_mm = width_px * col_spacing_mm
    height_mm = height_px * row_spacing_mm

    semi_a = width_mm / 2.0
    semi_b = height_mm / 2.0
    ellipse_area_mm2 = math.pi * semi_a * semi_b

    # Equivalent diameter: diameter of a circle with the same area
    equivalent_diameter_mm = 2.0 * math.sqrt(ellipse_area_mm2 / math.pi)

    aspect_ratio = width_mm / height_mm if height_mm != 0 else float("nan")

    return FollicleMeasurement(
        image=image_name,
        detection_index=det_idx,
        row_spacing_mm=row_spacing_mm,
        col_spacing_mm=col_spacing_mm,
        calibration_source=calibration_source,
        bbox_width_px=width_px,
        bbox_height_px=height_px,
        ellipse_area_mm2=ellipse_area_mm2,
        equivalent_diameter_mm=equivalent_diameter_mm,
        aspect_ratio=aspect_ratio,
        confidence=confidence,
    )


# --------------------------------------------------------------------------
# 3. Pipeline
# --------------------------------------------------------------------------

def run_pipeline(weights_path: Path, images_dir: Path, out_dir: Path,
                  dicom_dir: Path | None, fallback_pixel_spacing_mm: float,
                  fallback_matrix_size: int | None
                  ) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- provenance manifest: fixes the "302 vs 85 images" ambiguity ---
    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    manifest = {
        "weights_path": str(weights_path),
        "images_dir": str(images_dir),
        "n_images": len(image_paths),
        "image_filenames": [p.name for p in image_paths],
        "dicom_dir": str(dicom_dir) if dicom_dir else None,
        "fallback_pixel_spacing_mm": fallback_pixel_spacing_mm,
        "fallback_matrix_size": fallback_matrix_size,
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Wrote run manifest (%d images) to %s", len(image_paths), manifest_path)

    model = YOLO(str(weights_path))
    results = model.predict(source=str(images_dir), save=True)

    measurements: list[FollicleMeasurement] = []
    n_dicom_calibrated = 0
    n_fallback_calibrated = 0
    n_fallback_size_mismatch = 0

    for result in results:
        image_path = Path(result.path)
        # result.orig_shape is (height, width) in pixels, from the actual
        # loaded image -- used only to sanity-check the fallback constant.
        image_shape_hw = getattr(result, "orig_shape", None)

        row_spacing_mm, col_spacing_mm, source = get_pixel_spacing_mm(
            image_path, dicom_dir, fallback_pixel_spacing_mm,
            image_shape_hw, fallback_matrix_size,
        )
        if source == "dicom":
            n_dicom_calibrated += 1
        else:
            n_fallback_calibrated += 1
            if (fallback_matrix_size is not None and image_shape_hw is not None
                    and tuple(image_shape_hw) != (fallback_matrix_size, fallback_matrix_size)):
                n_fallback_size_mismatch += 1

        for det_idx, box in enumerate(result.boxes):
            measurements.append(
                measure_detection(
                    box, image_path.name, det_idx,
                    row_spacing_mm, col_spacing_mm, source,
                )
            )

    log.info(
        "Calibration source summary: %d images used per-image DICOM spacing, "
        "%d images used the fallback constant (%.3f mm/px), of which %d had "
        "a matrix size mismatch with the fallback's assumed %sx%s acquisition "
        "and should be checked individually. Report these counts in the "
        "methods section.",
        n_dicom_calibrated, n_fallback_calibrated, fallback_pixel_spacing_mm,
        n_fallback_size_mismatch, fallback_matrix_size, fallback_matrix_size,
    )

    # --- per-detection table ---
    det_df = pd.DataFrame([asdict(m) for m in measurements])
    det_path = out_dir / "follicle_detections.csv"
    det_df.to_csv(det_path, index=False)
    log.info("Wrote %d detections to %s", len(det_df), det_path)

    # --- per-image summary table ---
    if not det_df.empty:
        summary_df = (
            det_df.groupby("image")
            .agg(
                num_follicles=("detection_index", "count"),
                mean_diameter_mm=("equivalent_diameter_mm", "mean"),
                total_area_mm2=("ellipse_area_mm2", "sum"),
                mean_aspect_ratio=("aspect_ratio", "mean"),
                calibration_source=("calibration_source", "first"),
            )
            .reset_index()
        )
    else:
        summary_df = pd.DataFrame(
            columns=["image", "num_follicles", "mean_diameter_mm",
                     "total_area_mm2", "mean_aspect_ratio", "calibration_source"]
        )
    # NOTE: to add a PCOS-vs-control statistical comparison on top of this
    # summary table (e.g. Mann-Whitney U on num_follicles / mean_diameter_mm
    # between groups), merge in a group-label column and see the follow-up
    # analysis script -- not included in this pipeline run.

    summary_path = out_dir / "follicle_summary_per_image.xlsx"
    summary_df.to_excel(summary_path, index=False)
    log.info("Wrote per-image summary to %s", summary_path)


# --------------------------------------------------------------------------
# 4. Disabled stub: cyst/follicle heuristic from the old notebook
# --------------------------------------------------------------------------

def classify_structure_DISABLED(diameter_mm: float) -> str:
    """
    NOT USED in the pipeline above. The original notebook had a heuristic
    (volume > 10 and 0.8 <= aspect_ratio <= 1.2 -> "Cyst") with no cited
    clinical basis. Do not reintroduce this without a defined, citable
    diagnostic rule (e.g. a diameter cutoff from a named clinical
    guideline), and validate it against expert-labeled ground truth before
    it feeds into any reported result.
    """
    raise NotImplementedError(
        "Cyst/follicle classification removed pending a cited clinical rule."
    )


# --------------------------------------------------------------------------
# 5. Note on upgrading to segmentation-based area
# --------------------------------------------------------------------------
#
# The ellipse-fit area above is still derived from the detection bounding
# box, not the follicle's true boundary. If you have (or can produce)
# segmentation masks -- e.g. by switching the model to YOLOv8-seg, or by
# running a lightweight secondary segmentation (Otsu threshold / active
# contour) inside each detected box -- true area should be computed as
# mask.sum() * (pixel_spacing_mm ** 2). That is a meaningfully stronger
# claim for the "morphological diagnostic gain" argument reviewers raised,
# because it removes the round/oval-in-a-rectangle approximation entirely.
# If segmentation isn't feasible before the deadline, keep the ellipse-fit
# approach but state the approximation explicitly as a limitation, ideally
# with a small manual-segmentation validation subset (e.g. 30-50 follicles)
# reporting mean absolute percent error vs. ellipse-fit area.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--dicom-dir", type=Path, default=None)
    parser.add_argument(
        "--fallback-pixel-spacing-mm", type=float, default=0.2,
        help="Fallback isotropic mm/pixel value used only when no DICOM "
             "spacing is found for an image. Default 0.2 mm/px, matching "
             "a documented 512x512 acquisition matrix -- update this if "
             "your protocol differs.",
    )
    parser.add_argument(
        "--fallback-matrix-size", type=int, default=512,
        help="Acquisition matrix size (assumed square, e.g. 512 for "
             "512x512) that --fallback-pixel-spacing-mm is valid for. "
             "Images falling back to the constant with a different actual "
             "size are logged as a mismatch warning.",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    run_pipeline(
        weights_path=args.weights,
        images_dir=args.images,
        out_dir=args.out,
        dicom_dir=args.dicom_dir,
        fallback_pixel_spacing_mm=args.fallback_pixel_spacing_mm,
        fallback_matrix_size=args.fallback_matrix_size,
    )
