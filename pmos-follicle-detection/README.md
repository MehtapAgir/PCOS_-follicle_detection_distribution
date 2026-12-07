# Follicle detection and size phenotyping in transvaginal ultrasound for PMOS

Code and derived results for the manuscript *Follicle Detection and Size Phenotyping in Transvaginal Ultrasound for PMOS (Formerly PCOS): Development and External Validation* (citation to be added).

PMOS (polyendocrine metabolic ovarian syndrome) is the 2026 consensus name for polycystic ovary syndrome (Teede et al., Lancet 2026;407(10545):2329-2339). Dataset names (PCOSGen) and the dataset class label "PCO" keep the older wording.

## What is here

| Folder | Contents |
|---|---|
| `scripts/01_data_integrity/` | Near-duplicate and source-scan matching (SIFT + CLAHE + FLANN ratio 0.75 + RANSAC `estimateAffinePartial2D`). Used to build scan-grouped splits and to check overlap between datasets. |
| `scripts/02_ruler_calibration/` | `ruler3.py`: detects the Philips ruler ticks and converts pixels to mm (calibrated for 142 of 301 images). |
| `scripts/03_morphometry/` | Follicle counts and diameters from boxes (ellipse-in-box, diameter = sqrt(w*h)), group comparisons (Mann-Whitney, rank-biserial, bootstrap CI, Benjamini-Hochberg), and the figure. |
| `scripts/04_detection_eval/` | RF-DETR (Small) and YOLOv8n inference, own AP scorer (all-point interpolation, greedy IoU matching, IoU 0.5 to 0.95), image and scan-cluster bootstrap CIs, scan-level discrimination (AUC). |
| `results/` | Derived tables and the figure that the manuscript reports. |

No images are included. Please download the datasets from their original sources (below) and respect their licences.

## Data sources

- Development: Borna et al., *Front Physiol* 2025;16:1520898, https://github.com/HananSaadat/ovarian_ultrasound_dataset (301 images: Normal 41, Dominant Follicle 144, PCO 116).
- External validation: PCOSGen, 298 images derived from 19 source scans.

## Model weights

The RF-DETR (Small) detector was trained in Roboflow (512x512 stretch, horizontal flip) on the Frontiers images. The checkpoint is about 132 MB, so it is not stored in git. `[Add the release / Zenodo link here]`. Place it at `weights/frontiers_rfdetr_small_weights.pt`.

## Environment

Versions used for the reported numbers: Python 3.10 to 3.13, `rfdetr` 1.12.1, `ultralytics` 8.4.220, `torch` 2.15, `opencv-python` 5.0, `numpy` 2.5, `pandas` 3.0, `scipy` 1.18, `scikit-learn` 1.9.

```bash
pip install -r requirements.txt
```

## Running the scripts

Scripts expect to be run from the repository root. Paths are relative and sit at the top of each file; edit them if your layout differs.

- `01_data_integrity` and `02_ruler_calibration` read the images from a local copy of the Frontiers dataset, one subfolder per class. In `frontiers_indep.py`, `cross.py` and `ruler3.py` the dataset path is set near the top; `source_clusters.py` points at the PCOSGen Roboflow export.
- `03_morphometry` also needs the YOLO-format box export of the Frontiers images (`train/valid/test`).
- `04_detection_eval` uses a `work/ext/` folder: `fr/test/{images,labels}`, `pcosgen/{train,valid,test}/{images,labels}`, plus `data_abs.yaml` for YOLOv8n training. Order: `infer_rfdetr_*.py`, `train_yolov8n.py`, `infer_yolov8n.py`, then `evalext.py`, `ext_discrim.py`, `boot.py`, `boot_yolo.py`.

The tables in `results/` are the exact outputs behind the manuscript, so the statistics can be checked without the images.

## Limitations to keep in mind

- Boxes come from a single annotator, with no independent clinician review.
- mm values rely on automatic ruler detection and were not compared with manual measurements.
- The PCOSGen set contains only 19 source scans, so uncertainty is reported at scan level.
- The YOLOv8n baseline is a single seed trained on CPU.

## Licence

Code: MIT (see `LICENSE`). Datasets and model weights keep their own licences.
