"""
PCOS vs. control statistical comparison.

Takes the per-image summary table produced by follicle_postprocessing.py
(follicle_summary_per_image.xlsx) plus a group-label file, and reports
group differences in follicle count, area, diameter, and aspect ratio
with effect sizes, confidence intervals, and multiple-comparison
correction -- addressing Point 4 of the response letter ("vague
morphological diagnostic gains").

Why not just a p-value:
  - A p-value alone doesn't say how big the difference is. We report
    rank-biserial correlation (effect size for Mann-Whitney U) alongside
    it, since follicle-count/area/diameter distributions are typically
    right-skewed rather than normal.
  - Testing four outcomes (count, area, diameter, aspect ratio) on the
    same two groups inflates the false-positive rate if left
    uncorrected. Benjamini-Hochberg FDR correction is applied across
    the four tests.
  - Bootstrap 95% confidence intervals are reported for each group's
    median, since these are easier for a clinical reader to interpret
    than a raw p-value.

Usage:
    python group_comparison.py \
        --summary results/follicle_summary_per_image.xlsx \
        --labels group_labels.csv \
        --out results/group_comparison.xlsx

group_labels.csv must have two columns: "image", "group" (values
"PCOS" or "control" -- edit GROUP_A / GROUP_B below if your labels
differ).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GROUP_A = "PCOS"
GROUP_B = "control"

OUTCOME_COLUMNS = [
    "num_follicles",
    "mean_diameter_mm",
    "total_area_mm2",
    "mean_aspect_ratio",
]


def bootstrap_median_ci(values: np.ndarray, n_boot: int = 5000,
                         ci: float = 0.95, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap CI for the median. Non-parametric, matches
    the non-parametric group test used below."""
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot_medians = np.array([
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ])
    lower = np.percentile(boot_medians, (1 - ci) / 2 * 100)
    upper = np.percentile(boot_medians, (1 + ci) / 2 * 100)
    return (float(lower), float(upper))


def rank_biserial_effect_size(a: np.ndarray, b: np.ndarray, u_stat: float) -> float:
    """Effect size for Mann-Whitney U, in [-1, 1]. 0 = no effect,
    magnitude ~0.1/0.3/0.5 conventionally read as small/medium/large."""
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return float("nan")
    return 1 - (2 * u_stat) / (n_a * n_b)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Return BH-adjusted (FDR) p-values, same order as input."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the largest p-value down
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty(n)
    out[order] = adjusted
    return out.tolist()


def compare_groups(summary_df: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    merged = summary_df.merge(labels_df, on="image", how="inner")

    missing = set(summary_df["image"]) - set(labels_df["image"])
    if missing:
        print(f"WARNING: {len(missing)} images in the summary table have no "
              f"group label and were excluded from the comparison: "
              f"{sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}")

    group_a = merged[merged["group"] == GROUP_A]
    group_b = merged[merged["group"] == GROUP_B]
    print(f"Group sizes: {GROUP_A} n={len(group_a)}, {GROUP_B} n={len(group_b)}")

    rows = []
    raw_p_values = []

    for col in OUTCOME_COLUMNS:
        a_vals = group_a[col].dropna().to_numpy()
        b_vals = group_b[col].dropna().to_numpy()

        if len(a_vals) < 2 or len(b_vals) < 2:
            print(f"WARNING: not enough data to test '{col}' -- skipping.")
            continue

        u_stat, p_value = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
        effect_size = rank_biserial_effect_size(a_vals, b_vals, u_stat)

        a_ci = bootstrap_median_ci(a_vals)
        b_ci = bootstrap_median_ci(b_vals)

        rows.append({
            "outcome": col,
            f"{GROUP_A}_n": len(a_vals),
            f"{GROUP_A}_median": float(np.median(a_vals)),
            f"{GROUP_A}_95CI_low": a_ci[0],
            f"{GROUP_A}_95CI_high": a_ci[1],
            f"{GROUP_B}_n": len(b_vals),
            f"{GROUP_B}_median": float(np.median(b_vals)),
            f"{GROUP_B}_95CI_low": b_ci[0],
            f"{GROUP_B}_95CI_high": b_ci[1],
            "mann_whitney_U": float(u_stat),
            "p_value_raw": float(p_value),
            "rank_biserial_effect_size": effect_size,
        })
        raw_p_values.append(float(p_value))

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        result_df["p_value_BH_adjusted"] = benjamini_hochberg(raw_p_values)
    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True,
                         help="Path to follicle_summary_per_image.xlsx "
                              "from follicle_postprocessing.py")
    parser.add_argument("--labels", type=Path, required=True,
                         help="CSV with columns: image, group "
                              f"(values '{GROUP_A}' / '{GROUP_B}')")
    parser.add_argument("--out", type=Path, default=Path("group_comparison.xlsx"))
    args = parser.parse_args()

    summary_df = pd.read_excel(args.summary)
    labels_df = pd.read_csv(args.labels)

    result_df = compare_groups(summary_df, labels_df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_excel(args.out, index=False)
    print(f"Wrote comparison table to {args.out}")
    print(result_df.to_string(index=False))
