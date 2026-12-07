#!/usr/bin/env python3
"""
HFEA 2015-2016 cohort builder for the QML-IVF journal extension.

Usage:
    python3 hfea_cohort.py INPUT.(csv|tsv|xlsx) OUTDIR [--cycle fresh|frozen|both]
                           [--unknown drop|zero] [--seed 42]

What it does
  1. Normalises column names (the raw file has double spaces and typos).
  2. Applies the cohort filters step by step and logs row counts (flow.csv)
     for a TRIPOD/CONSORT-style flow diagram.
  3. Builds the target (live birth per embryo transfer) and drops every
     outcome / post-transfer column (leak list is written to leak_columns.txt).
  4. Parses banded/ordinal fields (age band, '>=5' counts).
  5. Writes a temporal split (train = 2015, test = 2016) and a nested,
     stratified ordering ('q_order') so the first n rows of the training set
     give stratified subsamples for the quantum learning curve.

Nothing here reads patient identifiers: the file has none, so folds cannot be
grouped by patient. Say so in the limitations.
"""
import argparse, json, os, re, sys
import numpy as np
import pandas as pd


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def load(path):
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
        df = pd.read_csv(path, sep=sep, low_memory=False)
    df.columns = [norm(c) for c in df.columns]
    return df


def num(s):
    """Numeric parse that understands '>=5' style censored counts."""
    s = s.astype(str).str.strip()
    s = s.str.replace(r"^>=\s*", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


AGE_ORDER = {"18 - 34": 0, "18-34": 0, "35-37": 1, "38-39": 2,
             "40-42": 3, "43-44": 4, "45-50": 5}

HISTORY = [
    "Total Number of Previous cycles, Both IVF and DI",
    "Total Number of Previous treatments, Both IVF and DI at clinic",
    "Total Number of Previous IVF cycles",
    "Total Number of Previous DI cycles",
    "Total number of previous pregnancies, Both IVF and DI",
    "Total number of IVF pregnancies",
    "Total number of DI pregnancies",
    # NB: these are PRIOR live births (history), not this cycle's outcome.
    "Total number of live births - conceived through IVF or DI",
    "Total number of live births - conceived through IVF",
    "Total number of live births - conceived through DI",
]
FLAGS = [
    "Type of Infertility - Female Primary", "Type of Infertility - Female Secondary",
    "Type of Infertility - Male Primary", "Type of Infertility - Male Secondary",
    "Type of Infertility -Couple Primary", "Type of Infertility -Couple Secondary",
    "Cause of Infertility - Tubal disease", "Cause of Infertility - Ovulatory Disorder",
    "Cause of Infertility - Male Factor", "Cause of Infertility - Patient Unexplained",
    "Cause of Infertility - Endometriosis", "Cause of Infertility - Cervical factors",
    "Cause of Infertility - Female Factors",
    "Cause of Infertility - Partner Sperm Concentration",
    "Cause of Infertility - Partner Sperm Morphology",
    "Causes of Infertility - Partner Sperm Motility",
    "Cause of Infertility - Partner Sperm Immunological factors",
    "Stimulation used", "Elective Single Embryo Transfer", "PGD", "PGS",
]
AT_TRANSFER = ["Embryos Transfered", "Total Embryos Created",
               "Fresh Eggs Collected", "Total Eggs Mixed"]

# Everything that is only known after the transfer, plus raw dates.
LEAK_PREFIXES = ("Heart ",)
LEAK_EXACT = [
    "Live Birth Occurrence", "Number of Live Births", "Early Outcome",
    "Number of foetal sacs with fetal pulsation",
    "Date patient started trying to become pregnant OR date of last pregnancy",
    "Date of Egg Collection", "Date of Egg Thawing", "Date of Egg Mixing",
    "Date of Embryo Thawing", "Date of Embryo Transfer",
    "Embryos Stored For Use By Patient",
    "Embryos (from Eggs Micro-injected) Stored For Use By Patient",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("outdir")
    ap.add_argument("--cycle", choices=["fresh", "frozen", "both"], default="fresh")
    ap.add_argument("--unknown", choices=["drop", "zero"], default="drop",
                    help="rows with a transfer but no recorded early outcome and no live birth")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    df = load(a.input)
    flow = []

    def step(name, d):
        flow.append({"step": name, "rows": int(len(d))})
        print(f"{name:<70s} {len(d):>9,d}")
        return d

    need = ["Patient Age at Treatment", "Year of Treatment", "Type of treatment - IVF or DI",
            "Egg Source", "Patient acting as Surrogate", "Donated embryo",
            "Main Reason for Producing Embroys Storing Eggs", "Embryos Transfered",
            "Fresh Cycle", "Frozen Cycle", "Live Birth Occurrence", "Early Outcome"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"Missing expected columns after whitespace normalisation: {miss}\n"
                 f"First 15 columns found: {list(df.columns)[:15]}")

    df = df.reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    df = step("All rows in file", df)

    df["year"] = num(df["Year of Treatment"])
    df = step("Year of treatment 2015-2016", df[df["year"].isin([2015, 2016])])
    df = step("IVF (not DI)", df[df["Type of treatment - IVF or DI"].astype(str).str.strip().str.upper() == "IVF"])
    df = step("Own eggs (Egg Source = Patient)", df[df["Egg Source"].astype(str).str.strip().str.lower() == "patient"])
    df = step("Not surrogate, not donated embryo",
              df[(num(df["Patient acting as Surrogate"]) == 0) & (num(df["Donated embryo"]) == 0)])
    df = step("Main reason = Treatment Now (drops egg/embryo-storage cycles)",
              df[df["Main Reason for Producing Embroys Storing Eggs"].astype(str).str.strip().str.lower().str.startswith("treatment now")])
    df["n_transferred"] = num(df["Embryos Transfered"])
    df = step("At least one embryo transferred", df[df["n_transferred"] >= 1])

    if a.cycle == "fresh":
        df = step("Fresh cycles only", df[num(df["Fresh Cycle"]) == 1])
    elif a.cycle == "frozen":
        df = step("Frozen-embryo cycles only", df[num(df["Frozen Cycle"]) == 1])

    # Target: live birth per transfer cycle.
    lb = num(df["Live Birth Occurrence"])
    early_blank = df["Early Outcome"].isna() | (df["Early Outcome"].astype(str).str.strip() == "")
    unknown = (lb.fillna(0) != 1) & early_blank
    print(f"  transfer rows with no live birth AND blank early outcome: {int(unknown.sum()):,} "
          f"({unknown.mean():.1%}) -> '{a.unknown}'. Check what blank means in your file.")
    if a.unknown == "drop":
        df = step("Drop rows with unknown outcome (blank early outcome, no live birth)", df[~unknown])
        lb = num(df["Live Birth Occurrence"])
    df["y"] = (lb == 1).astype(int)

    # Features
    out = pd.DataFrame({"row_id": df["row_id"], "year": df["year"].astype(int), "y": df["y"]})
    out["age_ord"] = df["Patient Age at Treatment"].astype(str).str.strip().map(AGE_ORDER)
    if out["age_ord"].isna().any():
        bad = df.loc[out["age_ord"].isna(), "Patient Age at Treatment"].astype(str).value_counts().head(5)
        print("  WARNING unmapped age bands (add to AGE_ORDER):\n", bad.to_string())
    for c in HISTORY:
        if c in df.columns:
            out[c] = num(df[c])
    for c in FLAGS:
        if c in df.columns:
            out[c] = num(df[c]).fillna(0)
    if "Specific treatment type" in df.columns:
        t = df["Specific treatment type"].astype(str).str.strip().str.upper()
        out["icsi"] = (t == "ICSI").astype(int)
        out["treatment_unknown"] = (t == "UNKNOWN").astype(int)
    if "Sperm From" in df.columns:
        out["donor_sperm"] = (df["Sperm From"].astype(str).str.strip().str.lower() == "donor").astype(int)
    out["fresh"] = num(df["Fresh Cycle"]).fillna(0).astype(int)
    for c in AT_TRANSFER:
        if c in df.columns:
            out[c] = num(df[c])

    # Temporal split + nested stratified ordering for the quantum learning curve
    out["split"] = np.where(out["year"] == 2015, "train", "test")
    rng = np.random.default_rng(a.seed)
    pos = pd.Series(np.nan, index=out.index)
    tr = out["split"] == "train"
    for cls in (0, 1):
        idx = out.index[tr & (out["y"] == cls)].to_numpy()
        idx = rng.permutation(idx)
        pos.loc[idx] = (np.arange(len(idx)) + rng.random()) / max(len(idx), 1)
    out["q_order"] = pos.rank(method="first")
    out.loc[~tr, "q_order"] = np.nan

    pre = ["age_ord"] + [c for c in HISTORY + FLAGS if c in out.columns] + \
          [c for c in ("icsi", "treatment_unknown", "donor_sperm") if c in out.columns]
    groups = {"pre_treatment": pre,
              "at_transfer": pre + [c for c in AT_TRANSFER if c in out.columns]}

    out.to_csv(os.path.join(a.outdir, f"hfea_cohort_{a.cycle}.csv"), index=False)
    pd.DataFrame(flow).to_csv(os.path.join(a.outdir, "flow.csv"), index=False)
    json.dump(groups, open(os.path.join(a.outdir, "feature_groups.json"), "w"), indent=2)
    leaks = [c for c in df.columns if c in LEAK_EXACT or c.startswith(LEAK_PREFIXES)]
    open(os.path.join(a.outdir, "leak_columns.txt"), "w").write("\n".join(leaks))

    print("\nOutcome rate by split:")
    print(out.groupby("split")["y"].agg(["size", "mean"]).round(3).to_string())
    print("Live-birth rate by age band:")
    print(out.groupby("age_ord")["y"].agg(["size", "mean"]).round(3).to_string())
    print(f"\nWrote files to {a.outdir}")


if __name__ == "__main__":
    main()
