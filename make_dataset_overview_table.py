"""
Create a LaTeX table with dataset overview by question type and Bloom's Taxonomy level.

Reads DATA/data_full_with_annotations.csv and produces:
- Counts by question type (example_question_type)
- Counts by Bloom level (human_council)
- Cross-tabulation: question type x Bloom level

Output: DATA/dataset_overview_table.tex (snippet to paste into Table~\\ref{tab:dataset_overview})

Usage (from project root or optimized_experiment):
  python optimized_experiment/make_dataset_overview_table.py
  # or from optimized_experiment:
  python make_dataset_overview_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Paths relative to this script (repo root = script directory)
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "DATA"
ANNOTATIONS_CSV = DATA_DIR / "data_full_with_annotations.csv"
OUTPUT_TEX = DATA_DIR / "dataset_overview_table.tex"

# Canonical Bloom order (same as make_latex_metrics)
BLOOM_LEVEL_ORDER = ("REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE")
_BLOOM_LEVELS = BLOOM_LEVEL_ORDER


def _normalize_bloom(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "Other"
    s = str(text).strip().upper()
    if "RECALL" in s and "REMEMBER" not in s:
        return "REMEMBER"
    for lvl in _BLOOM_LEVELS:
        if lvl in s:
            return lvl
    return "Other"


# Display names for Moodle question types (paper: multiple-choice, numerical, true/false).
# These are the only question types in the dataset (75 items: 56 multichoice, 1 shortanswer, 18 truefalse).
QUESTION_TYPE_DISPLAY = {
    "multichoice": "Multiple-choice",
    "shortanswer": "Numerical",
    "truefalse": "True/False",
}
ALLOWED_RAW_TYPES = set(QUESTION_TYPE_DISPLAY)


def _normalize_question_type(raw) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    key = str(raw).strip().lower()
    return QUESTION_TYPE_DISPLAY.get(key)


def fleiss_kappa(counts: pd.DataFrame, n_raters: int) -> float:
    """
    Compute Fleiss' Kappa from a subjects x categories count matrix.

    counts: DataFrame or 2d array, shape (n_subjects, n_categories).
            counts[i, j] = number of raters who assigned category j to subject i.
            Each row must sum to n_raters.
    n_raters: number of raters (N).
    Returns: Kappa in [-1, 1]. >0.4 moderate, >0.6 substantial, >0.8 almost perfect.
    """
    import numpy as np

    arr = np.asarray(counts, dtype=float)
    n_subjects, n_categories = arr.shape
    n = n_subjects
    N = n_raters
    k = n_categories

    # P_i = (1/(N*(N-1))) * sum_j n_ij*(n_ij - 1)
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, N):
        raise ValueError(
            f"Each row must sum to n_raters={N}. Row sums: min={row_sums.min()}, max={row_sums.max()}"
        )
    P_i = (1.0 / (N * (N - 1))) * ((arr * (arr - 1)).sum(axis=1))
    P_bar = P_i.mean()

    # p_j = (1/(n*N)) * sum_i n_ij
    p_j = arr.sum(axis=0) / (n * N)
    P_e = (p_j ** 2).sum()

    if P_e >= 1.0:
        return 0.0
    kappa = (P_bar - P_e) / (1.0 - P_e)
    return float(kappa)


def main():
    parser = argparse.ArgumentParser(description="Generate dataset overview LaTeX table")
    parser.add_argument(
        "--data",
        type=Path,
        default=ANNOTATIONS_CSV,
        help="Path to data_full_with_annotations.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_TEX,
        help="Output .tex file path",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset not found: {args.data}")

    df = pd.read_csv(args.data)

    if "example_question_type" not in df.columns:
        raise ValueError(
            f"Missing column 'example_question_type'. Columns: {list(df.columns)}"
        )
    if "human_council" not in df.columns:
        raise ValueError(f"Missing column 'human_council'. Columns: {list(df.columns)}")

    # Human rater columns (exclude human_council = consensus)
    human_cols = sorted(
        c for c in df.columns
        if c.startswith("human_") and c != "human_council"
    )
    if len(human_cols) < 2:
        print("Warning: Need at least 2 human evaluator columns for Fleiss' Kappa. Skipping.")
    else:
        # Build subjects x categories count matrix (only rows with all raters present)
        df_h = df[human_cols].copy()
        for c in human_cols:
            df_h[c] = df_h[c].apply(_normalize_bloom)
        mask = df_h.apply(
            lambda row: row.notna().all() and (row.astype(str).str.strip() != "").all(),
            axis=1,
        )
        df_complete = df_h[mask]
        if len(df_complete) == 0:
            print("Warning: No rows with all human ratings non-missing. Skipping Fleiss' Kappa.")
        else:
            categories = pd.Series(df_complete.values.ravel()).dropna().unique().tolist()
            cat_order = [b for b in BLOOM_LEVEL_ORDER if b in categories]
            cat_order += [c for c in categories if c not in cat_order]
            n_raters = len(human_cols)
            n_subjects = len(df_complete)
            matrix = pd.DataFrame(0, index=range(n_subjects), columns=cat_order)
            for idx in range(len(df_complete)):
                for v in df_complete.iloc[idx]:
                    if v in matrix.columns:
                        matrix.iloc[idx, matrix.columns.get_loc(v)] += 1
            kappa = fleiss_kappa(matrix.values, n_raters=n_raters)
            print(f"\nFleiss' Kappa (human evaluators): {kappa:.4f}")
            print(f"  (n = {n_subjects} items, {n_raters} raters: {human_cols})")
            if kappa < 0.4:
                print("  Interpretation: poor / fair agreement")
            elif kappa < 0.6:
                print("  Interpretation: moderate agreement")
            elif kappa < 0.8:
                print("  Interpretation: substantial agreement")
            else:
                print("  Interpretation: almost perfect agreement")

    # Normalized columns
    df = df.copy()
    df["qtype"] = df["example_question_type"].apply(_normalize_question_type)
    raw_types = set(df["example_question_type"].dropna().astype(str).str.strip().str.lower())
    if not raw_types.issubset(ALLOWED_RAW_TYPES):
        unknown = raw_types - ALLOWED_RAW_TYPES
        raise ValueError(
            f"Dataset contains question types not in {list(ALLOWED_RAW_TYPES)}: {unknown}. "
            "Expected only: multichoice, shortanswer, truefalse."
        )
    df = df[df["qtype"].notna()]  # drop any unmapped (should be none after check)
    df["bloom"] = df["human_council"].apply(_normalize_bloom)

    # Bloom levels: only REMEMBER, UNDERSTAND, APPLY, ANALYZE (and Other if present)
    bloom_levels = [b for b in BLOOM_LEVEL_ORDER if (df["bloom"] == b).any()]
    if (df["bloom"] == "Other").any():
        bloom_levels.append("Other")

    # Row order: always Multiple-choice, Numerical, True/False (only these three in dataset)
    row_order = ["Multiple-choice", "Numerical", "True/False"]

    # Cross-tab: rows = question type, columns = Bloom level
    ct = pd.crosstab(df["qtype"], df["bloom"])
    # Ensure columns in desired order
    for b in bloom_levels:
        if b not in ct.columns:
            ct[b] = 0
    ct = ct[[c for c in bloom_levels if c in ct.columns]]
    # Ensure all three question-type rows in fixed order (0 if none)
    ct = ct.reindex(row_order).fillna(0).astype(int)

    # Add Total column and Total row
    ct["Total"] = ct.sum(axis=1)
    total_row = ct.sum(axis=0)
    total_row.name = "Total"
    ct = pd.concat([ct, total_row.to_frame().T])

    # Build LaTeX
    lines = []
    n_cols = len(ct.columns)
    col_spec = "l" + "r" * (n_cols - 1) + "r"  # first column left, rest right
    lines.append("\\begin{tabular}{" + col_spec + "}")
    lines.append("\\hline")

    # Header: Question type | Remember | Understand | ... | Total
    header_cells = ["Question type"] + [str(b).capitalize() for b in ct.columns]
    lines.append(" & ".join(header_cells) + " \\\\")
    lines.append("\\hline")

    for idx in ct.index:
        row_cells = [idx.replace(" ", "\\ ")] + [str(int(ct.loc[idx, c])) for c in ct.columns]
        lines.append(" & ".join(row_cells) + " \\\\")

    lines.append("\\hline")
    lines.append("\\end{tabular}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Dataset: {args.data}")
    print(f"Total items: {len(df)}")
    print(f"Question types: {row_order}")
    print(f"Bloom levels: {bloom_levels}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
