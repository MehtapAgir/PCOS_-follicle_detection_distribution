"""
PCOS vs control follicle morphometry on the PCOSGen-derived Roboflow export
(YOLOv8 *box* format, single class 'follicle'), using the annotated boxes.

Units: PIXELS. PCOSGen has no DICOM / pixel-spacing metadata, so no mm
conversion is attempted (all images are 300x300 px).
Follicle size: a follicle is modelled as the ellipse inscribed in its box.
  area_px2     = pi/4 * w * h
  diameter_px  = sqrt(w * h)      (diameter of the circle with equal area)
  aspect_ratio = max(w, h) / min(w, h)

Inference is at IMAGE level (one row per image); BH-FDR across the 4 outcomes.
Effect size: rank-biserial r = 2*U_PCOS/(n1*n2) - 1  (positive = PCOS larger).

Usage:
  python3 pcosgen_box_analysis.py --export-dir <yolov8 export> \
      --manifest selection_manifest.csv --out <outdir>
"""
import argparse, csv, glob, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

IMG_PX = 300
GROUP_MAP = {"pcos_positive": "PCOS", "normal_control": "control"}
OUTCOMES = ["num_follicles", "mean_diameter_px", "total_area_px2", "mean_aspect_ratio"]


def boot_median_ci(v, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    m = np.array([np.median(rng.choice(v, len(v), replace=True)) for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    a = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(a, 0, 1); return out


def load(export_dir, manifest):
    grp = {r["zenodo_image"]: GROUP_MAP[r["class"]] for r in csv.DictReader(open(manifest))}
    rows = []
    for split in ("train", "valid", "test"):
        for lp in sorted(glob.glob(f"{export_dir}/{split}/labels/*.txt")):
            m = re.match(r"(image\d+)", os.path.basename(lp))
            img = m.group(1) + ".jpg"
            for line in open(lp).read().splitlines():
                t = line.split()
                if len(t) != 5:
                    continue
                w, h = float(t[3]) * IMG_PX, float(t[4]) * IMG_PX
                rows.append(dict(image=img, split=split, group=grp[img], w_px=w, h_px=h,
                                 area_px2=np.pi / 4 * w * h, diameter_px=np.sqrt(w * h),
                                 aspect_ratio=max(w, h) / min(w, h)))
        # images with no label lines still count (zero follicles)
        for lp in glob.glob(f"{export_dir}/{split}/labels/*.txt"):
            m = re.match(r"(image\d+)", os.path.basename(lp)); img = m.group(1) + ".jpg"
            if not any(r["image"] == img for r in rows[-5000:]) and not open(lp).read().strip():
                rows.append(dict(image=img, split=split, group=grp[img], w_px=np.nan, h_px=np.nan,
                                 area_px2=np.nan, diameter_px=np.nan, aspect_ratio=np.nan, empty=True))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    f = load(a.export_dir, a.manifest)
    f["empty"] = f.get("empty", False).fillna(False) if "empty" in f else False
    det = f[~f["empty"].astype(bool)].drop(columns=["empty"])
    det.to_csv(out / "follicles_per_box.csv", index=False)

    # per-image summary (includes zero-follicle images)
    imgs = f[["image", "split", "group"]].drop_duplicates()
    g = det.groupby("image")
    s = imgs.merge(pd.DataFrame({
        "num_follicles": g.size(),
        "mean_diameter_px": g["diameter_px"].mean(),
        "median_diameter_px": g["diameter_px"].median(),
        "total_area_px2": g["area_px2"].sum(),
        "mean_aspect_ratio": g["aspect_ratio"].mean()}).reset_index(), on="image", how="left")
    s["num_follicles"] = s["num_follicles"].fillna(0).astype(int)
    s["total_area_px2"] = s["total_area_px2"].fillna(0.0)
    s.to_csv(out / "per_image_summary.csv", index=False)

    A, B = s[s.group == "PCOS"], s[s.group == "control"]
    rows = []
    for c in OUTCOMES:
        x, y = A[c].dropna().to_numpy(), B[c].dropna().to_numpy()
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        r = 2 * u / (len(x) * len(y)) - 1
        rows.append({"outcome": c, "PCOS_n": len(x), "PCOS_median": np.median(x),
                     "PCOS_CI_low": boot_median_ci(x)[0], "PCOS_CI_high": boot_median_ci(x)[1],
                     "control_n": len(y), "control_median": np.median(y),
                     "control_CI_low": boot_median_ci(y)[0], "control_CI_high": boot_median_ci(y)[1],
                     "U": u, "p_raw": p, "rank_biserial_r(+=PCOS larger)": r, "AUC": (r + 1) / 2})
    res = pd.DataFrame(rows); res["p_BH"] = bh(res["p_raw"])

    # per split consistency + per-follicle descriptives
    by_split = s.groupby(["split", "group"])["num_follicles"].agg(["count", "median", "mean"]).reset_index()
    fol = det.groupby("group")["diameter_px"].describe().reset_index()
    with pd.ExcelWriter(out / "group_comparison_px.xlsx") as xw:
        res.to_excel(xw, "image_level_tests", index=False)
        by_split.to_excel(xw, "count_by_split", index=False)
        fol.to_excel(xw, "per_follicle_diameter", index=False)
        s.to_excel(xw, "per_image", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("Images:", s.group.value_counts().to_dict(), "| zero-follicle images:",
          s[s.num_follicles == 0].group.value_counts().to_dict())
    print("Follicles (boxes):", det.group.value_counts().to_dict())
    print(res.round(4).to_string(index=False)); print(by_split.to_string(index=False))
    print(fol.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
