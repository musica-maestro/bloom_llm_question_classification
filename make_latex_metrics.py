from __future__ import annotations

"""
Utility script to aggregate all optimized experiment runs in DATA/
and generate LaTeX tables:

1. Accuracy table (overall + per Bloom level) for:
   - humans (human_1, human_2)
   - individual LLMs
   - council variants
2. Confusion matrices (per Bloom level) for the best:
   - human
   - LLM
   - council

Output file:
  DATA/metrics_tables.tex

NOTE:
- Assumes CSV files named experiment_results_optimized_run*_*.csv already exist.
- Assumes Bloom ground truth is in column 'human_council'.
- Icons in LaTeX require: \\usepackage{fontawesome5}
- Row colors require: \\usepackage[table]{xcolor}
"""

from pathlib import Path
import re
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Canonical order for Bloom levels (display and table/plot order)
BLOOM_LEVEL_ORDER = ("REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE")

_BLOOM_LEVELS = ("REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE")


def _normalize_bloom_level(text: str) -> str:
    """Normalize to one of REMEMBER/UNDERSTAND/APPLY/ANALYZE/EVALUATE/CREATE."""
    if not text or (isinstance(text, float) and np.isnan(text)):
        return "NOT_FOUND"
    s = str(text).strip().upper()
    # Treat RECALL / RECALLING as REMEMBER (Bloom: "retrieving, recognizing, and recalling")
    if "RECALL" in s and "REMEMBER" not in s:
        return "REMEMBER"
    for lvl in _BLOOM_LEVELS:
        if lvl in s:
            return lvl
    return "NOT_FOUND"


def parse_bloom_level_from_text(text: str) -> str:
    """Extract Bloom level from API/LLM response (e.g. 'BLOOM_LEVEL : APPLY\\nRATIONALE: ...')."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "NOT_FOUND"
    t = str(text).strip()
    if not t:
        return "NOT_FOUND"
    m = re.search(r"^\s*BLOOM_LEVEL\s*:\s*(.*)\s*$", t, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return _normalize_bloom_level(m.group(1))
    # Fallback: already a single level?
    return _normalize_bloom_level(t)


DATA_DIR = Path(__file__).resolve().parent / "DATA"
OUTPUT_TEX = DATA_DIR / "metrics_tables.tex"

# API LLM columns from bloom_tagging_results_*.xlsx (one row per question, merged on semantic_pattern)
API_LLM_COLUMNS = [
    "openai_gpt-5-nano",
    "openai_gpt-5-mini",
    "openai_gpt-5.2",
    "openai_gpt-oss-120b",
    "anthropic_claude-sonnet-4.5",
    "anthropic_claude-opus-4.5",
    "anthropic_claude-haiku-4.5",
    "x-ai_grok-code-fast-1",
    "x-ai_grok-4.1-fast",
    "google_gemini-2.5-pro",
    "google_gemini-2.5-flash",
    "deepseek_deepseek-v3.2",
    "z-ai_glm-4.7",
]


def _norm_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )


def get_predictions(full: pd.DataFrame, col: str) -> pd.Series:
    """Return prediction series for a column: parsed Bloom level for API LLM columns, else normalized."""
    raw = full[col]
    if col in API_LLM_COLUMNS:
        return raw.apply(parse_bloom_level_from_text)
    return _norm_series(raw)


def load_all_experiments() -> pd.DataFrame:
    csv_paths = sorted(DATA_DIR.glob("experiment_results_optimized_run*_*.csv"))
    if not csv_paths:
        raise FileNotFoundError("No experiment_results_optimized_run*_*.csv files found in DATA/")

    frames: List[pd.DataFrame] = []
    for run_idx, p in enumerate(csv_paths):
        df = pd.read_csv(p)
        df["source_file"] = p.name
        df["run_idx"] = run_idx
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)

    # Merge with human annotations from data_full_with_annotations.csv
    annotations_path = DATA_DIR / "data_full_with_annotations.csv"
    if annotations_path.exists():
        annotations_df = pd.read_csv(annotations_path)
        # Normalize semantic_pattern for merging
        if "semantic_pattern" in full.columns and "semantic_pattern" in annotations_df.columns:
            # Normalize semantic_pattern in both dataframes
            full["semantic_pattern_norm"] = _norm_series(full["semantic_pattern"])
            annotations_df["semantic_pattern_norm"] = _norm_series(annotations_df["semantic_pattern"])
            
            # Select only human evaluator columns to merge
            human_cols = [c for c in annotations_df.columns if c.lower().startswith("human_")]
            merge_cols = ["semantic_pattern_norm"] + human_cols
            
            # Merge on semantic_pattern
            full = full.merge(
                annotations_df[merge_cols],
                on="semantic_pattern_norm",
                how="left",
                suffixes=("", "_from_annotations")
            )
            
            # If there are duplicate columns (e.g., human_1 already exists), prefer the annotations file version
            for col in human_cols:
                if f"{col}_from_annotations" in full.columns:
                    # Replace original with merged version if original is missing/empty
                    mask = full[col].isna() | (full[col].astype(str).str.strip() == "")
                    full.loc[mask, col] = full.loc[mask, f"{col}_from_annotations"]
                    full = full.drop(columns=[f"{col}_from_annotations"])
            
            # Clean up temporary column
            full = full.drop(columns=["semantic_pattern_norm"])
        else:
            print("Warning: 'semantic_pattern' column not found in one or both dataframes. Skipping merge.")
    else:
        print(f"Warning: {annotations_path} not found. Skipping human evaluator merge.")

    # Merge API LLM results from ALL bloom_tagging*.xlsx (one file per run so variance is non-zero)
    bloom_xlsx_paths = sorted(DATA_DIR.glob("bloom_tagging*.xlsx"))
    if bloom_xlsx_paths:
        bloom_dfs: List[pd.DataFrame] = []
        for bloom_path in bloom_xlsx_paths:
            try:
                bdf = pd.read_excel(bloom_path, engine="openpyxl")
                bloom_dfs.append(bdf)
            except Exception as e:
                print(f"Warning: Could not read {bloom_path}: {e}. Skipping that file.")
        if bloom_dfs and "semantic_pattern" in full.columns and "semantic_pattern" in bloom_dfs[0].columns:
            api_cols = [c for c in API_LLM_COLUMNS if c in bloom_dfs[0].columns]
            if api_cols:
                n_runs = full["run_idx"].nunique()
                n_bloom = len(bloom_dfs)
                merged_parts: List[pd.DataFrame] = []
                for run_idx in range(n_runs):
                    part = full[full["run_idx"] == run_idx].copy()
                    # Align run_idx to bloom file (cycle if more runs than files)
                    bloom_idx = run_idx % n_bloom
                    bdf = bloom_dfs[bloom_idx]
                    part["_sp_norm"] = _norm_series(part["semantic_pattern"])
                    bdf_norm = bdf.copy()
                    bdf_norm["_sp_norm"] = _norm_series(bdf_norm["semantic_pattern"])
                    part = part.merge(
                        bdf_norm[["_sp_norm"] + api_cols],
                        on="_sp_norm",
                        how="left",
                    )
                    part = part.drop(columns=["_sp_norm"])
                    merged_parts.append(part)
                full = pd.concat(merged_parts, ignore_index=True)
                print(f"Merged {len(api_cols)} API LLM columns from {n_bloom} bloom_tagging file(s) (aligned by run).")
            else:
                print(f"Warning: No API LLM columns found in bloom_tagging xlsx. Expected any of: {API_LLM_COLUMNS[:3]}...")
        else:
            if not bloom_dfs:
                print("Warning: No bloom_tagging xlsx could be read.")
            else:
                print("Warning: 'semantic_pattern' missing in full or bloom_tagging xlsx. Skipping API LLM merge.")
    else:
        print("Warning: No bloom_tagging*.xlsx found in DATA/. Skipping API LLM merge.")

    # Normalize string columns to upper-case / trimmed
    for col in full.columns:
        if full[col].dtype == object:
            full[col] = _norm_series(full[col])

    return full


def compute_metrics(full: pd.DataFrame):
    if "HUMAN_COUNCIL" not in (c.upper() for c in full.columns):
        raise KeyError("Ground truth column 'human_council' not found in combined experiments.")

    # Find the actual case-sensitive column name
    gt_col = next(c for c in full.columns if c.upper() == "HUMAN_COUNCIL")
    gt_raw = _norm_series(full[gt_col])
    # Normalize GT so RECALL -> REMEMBER and other variants map to canonical levels
    gt = gt_raw.apply(_normalize_bloom_level)
    valid_mask = (gt != "NOT_FOUND")

    # Candidate predictor columns (exclude timing columns)
    predictor_cols: List[str] = []
    for c in full.columns:
        cu = c.upper()
        if cu.endswith("_TIME_SECONDS"):
            continue
        # Include all human evaluator columns (human_1, human_2, human_3, human_4, etc.)
        if cu.startswith("HUMAN_") and cu != "HUMAN_COUNCIL":
            predictor_cols.append(c)
        if any(
            cu.startswith(prefix)
            for prefix in [
                "QWEN3-8B",
                "GPT-OSS-20B",
                "DEEPSEEK-R1-8B",
                "PHI4-14B",
                "COUNCIL_",
            ]
        ):
            if cu != "HUMAN_COUNCIL":
                predictor_cols.append(c)
        # Include API LLM columns from bloom_tagging_results_*.xlsx (exact name match)
        if c in API_LLM_COLUMNS:
            predictor_cols.append(c)

    # Deduplicate while preserving order
    seen = set()
    predictors: List[str] = []
    for c in predictor_cols:
        if c not in seen:
            predictors.append(c)
            seen.add(c)

    # Bloom levels present in gt, in canonical order (Remember, Understand, Apply, Analyze, Evaluate, Create)
    present = {lvl for lvl in set(gt[valid_mask]) if lvl not in {"", "NOT_FOUND"}}
    levels = [l for l in BLOOM_LEVEL_ORDER if l in present]
    levels += sorted(present - set(BLOOM_LEVEL_ORDER))  # any extra levels not in canonical list

    # Accuracy per predictor, aggregated across runs with mean and std
    files = sorted(full["source_file"].unique())
    results: Dict[str, Dict] = {}
    for col in predictors:
        pred = get_predictions(full, col)

        per_run_overall: List[float] = []
        per_run_counts: List[int] = []
        per_run_unparsable: List[int] = []
        per_run_per_cat: Dict[str, List[float]] = {lvl: [] for lvl in levels}

        for f in files:
            f_mask = (full["source_file"] == f)
            # Include also empty / NOT_FOUND predictions as errors:
            # only require that ground truth is valid and row belongs to this run.
            mask = f_mask & valid_mask
            n = int(mask.sum())
            if n == 0:
                continue
            correct = int((pred[mask] == gt[mask]).sum())
            overall = correct / n
            per_run_overall.append(overall)
            per_run_counts.append(n)
            # Count non-parsable outputs in this run (NOT_FOUND or empty)
            n_unparsable = int(((pred[mask] == "NOT_FOUND") | (pred[mask] == "")).sum())
            per_run_unparsable.append(n_unparsable)

            for lvl in levels:
                m2 = mask & (gt == lvl)
                n2 = int(m2.sum())
                if n2 == 0:
                    continue
                c2 = int((pred[m2] == gt[m2]).sum())
                acc_lvl = c2 / n2
                per_run_per_cat[lvl].append(acc_lvl)

        if not per_run_overall:
            continue

        overall_mean = float(np.mean(per_run_overall))
        if len(per_run_overall) > 1:
            overall_std = float(np.std(per_run_overall, ddof=1))
        else:
            overall_std = 0.0

        per_cat_mean: Dict[str, float] = {}
        per_cat_std: Dict[str, float] = {}
        for lvl in levels:
            vals = per_run_per_cat[lvl]
            if not vals:
                continue
            per_cat_mean[lvl] = float(np.mean(vals))
            if len(vals) > 1:
                per_cat_std[lvl] = float(np.std(vals, ddof=1))
            else:
                per_cat_std[lvl] = 0.0

        mean_non_parsable = float(np.mean(per_run_unparsable)) if per_run_unparsable else 0.0

        results[col] = {
            "overall_mean": overall_mean,
            "overall_std": overall_std,
            "per_cat_mean": per_cat_mean,
            "per_cat_std": per_cat_std,
            "n_total": int(sum(per_run_counts)),
            "mean_non_parsable": mean_non_parsable,
        }

    names = list(results.keys())

    # Best per category: human, council (experiment), experiment_llm (individual from experiment), bloom_tagging (from bloom_tagging files)
    humans = [c for c in names if _category_of(c) == "human"]
    councils = [c for c in names if _category_of(c) == "council"]
    experiment_llms = [c for c in names if _category_of(c) == "experiment_llm"]
    bloom_tagging = [c for c in names if _category_of(c) == "bloom_tagging"]

    best: Dict[str, str] = {}
    for label, cols in (
        ("human", humans),
        ("council", councils),
        ("experiment_llm", experiment_llms),
        ("bloom_tagging", bloom_tagging),
    ):
        if not cols:
            continue
        best_col = max(cols, key=lambda c: results[c]["overall_mean"])
        best[label] = best_col

    # Confusion matrices for best in each category (human, council, experiment_llm, bloom_tagging)
    levels_confusion = list(BLOOM_LEVEL_ORDER)
    confusions: Dict[str, Dict] = {}
    for cat in ("human", "council", "experiment_llm", "bloom_tagging"):
        if cat not in best:
            continue
        col = best[cat]
        pred = get_predictions(full, col)
        mask = valid_mask & (pred != "") & (pred != "NOT_FOUND")
        y_true = gt[mask]
        y_pred = pred[mask]
        mat = {gt_lvl: {pr_lvl: 0 for pr_lvl in levels_confusion} for gt_lvl in levels_confusion}
        for t, p in zip(y_true, y_pred):
            if t in levels_confusion and p in levels_confusion:
                mat[t][p] += 1
        confusions[cat] = {"model": col, "matrix": mat}

    return {
        "levels": levels,
        "levels_confusion": levels_confusion,
        "predictors": predictors,
        "results": results,
        "best": best,
        "confusions": confusions,
    }


def _category_of(name: str) -> str:
    """Return human | council | bloom_tagging | experiment_llm (for row color/icon)."""
    u = name.upper()
    if u.startswith("HUMAN_") and u != "HUMAN_COUNCIL":
        return "human"
    if u.startswith("COUNCIL_"):
        return "council"
    if name in API_LLM_COLUMNS:
        return "bloom_tagging"  # from bloom_tagging*.xlsx (big models), light red
    return "experiment_llm"  # from experiment_results (individual LLMs), light blue


def category_of(name: str) -> str:
    """Legacy: human | council | llm (experiment_llm or bloom_tagging)."""
    cat = _category_of(name)
    if cat in ("experiment_llm", "bloom_tagging"):
        return "llm"
    return cat


def pretty_label(name: str) -> str:
    """Short pretty label for table."""
    u = name.upper()
    if u.startswith("HUMAN_") and u != "HUMAN_COUNCIL":
        # Extract number: human_3 -> "Human 3"
        num = u.replace("HUMAN_", "")
        return f"Human {num}"
    if u == "HUMAN_COUNCIL":
        return "Human council"
    if u.startswith("COUNCIL_"):
        # council_qwen3-8b -> Council (qwen3-8b)
        base = name.split("council_", 1)[-1]
        return f"Council ({base})"
    # API LLM columns: e.g. openai_gpt-5-nano -> OpenAI GPT-5-nano (replace _ with space, title case)
    if name in API_LLM_COLUMNS:
        return name.replace("_", " ").title()
    return name


def tex_icon(name: str) -> str:
    """Return LaTeX icon (requires \\usepackage{fontawesome5})."""
    cat = _category_of(name)
    if cat == "human":
        return "\\faUser"
    if cat == "council":
        # Network: central node with smaller nodes around (council = aggregator)
        return "\\faProjectDiagram"
    # experiment_llm and bloom_tagging: single robot icon (row color differentiates)
    return "\\faRobot"


def tex_rowcolor(name: str) -> str:
    """Return LaTeX row color (requires \\usepackage[table]{xcolor}). Green=human, light blue=experiment, light red=bloom_tagging."""
    cat = _category_of(name)
    if cat == "human":
        return "green!20"
    if cat in ("council", "experiment_llm"):
        return "blue!15"
    if cat == "bloom_tagging":
        return "red!20"
    return "white"


def generate_accuracy_table(meta) -> str:
    levels: List[str] = meta["levels"]
    predictors: List[str] = meta["predictors"]
    results = meta["results"]

    # Order rows by overall mean accuracy (descending)
    predictors_sorted = sorted(
        predictors, key=lambda name: results[name]["overall_mean"], reverse=True
    )

    header_cols = ["Category", "\\textbf{Overall (\\%)}"] + [f"{lvl.title()} (\\%)" for lvl in levels]
    lines: List[str] = []
    lines.append("% Accuracy table (overall + per Bloom level)")
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append("\\resizebox{\\textwidth}{!}{")
    lines.append("\\begin{tabular}{l" + "r" * len(header_cols[1:]) + "}")
    lines.append("\\hline")
    lines.append(" & ".join(header_cols) + " \\\\")
    lines.append("\\hline")

    for name in predictors_sorted:
        res = results[name]
        overall_mean = res["overall_mean"]
        overall_std = res["overall_std"]
        per_cat_mean = res["per_cat_mean"]
        per_cat_std = res["per_cat_std"]
        icon = tex_icon(name)
        label = pretty_label(name)
        rowcolor = tex_rowcolor(name)

        # Overall accuracy as percentage (mean ± std); use \pm (one backslash in output)
        overall_tex = f"${overall_mean * 100:.1f} \\pm {overall_std * 100:.1f}\\%$"

        lines.append(f"\\rowcolor{{{rowcolor}}}")
        row = [f"{icon}~{label}", overall_tex]
        for lvl in levels:
            if lvl not in per_cat_mean:
                row.append("--")
            else:
                m = per_cat_mean[lvl]
                s = per_cat_std.get(lvl, 0.0)
                row.append(f"${m * 100:.1f} \\pm {s * 100:.1f}\\%$")
        lines.append(" & ".join(row) + " \\\\")

    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("}")
    lines.append("\\caption{Accuracy (overall and per Bloom level) for human evaluators, individual LLMs, and council variants. Legend: green = Human; blue = Council / experiment LLM; red = Bloom tagging (API LLMs).}")
    lines.append("\\label{tab:table1}")
    lines.append("\\end{table}")
    lines.append("")
    return "\n".join(lines)


# Confusion matrix LaTeX tables removed from output; only plots are generated.


def plot_confusion_matrices(meta) -> None:
    """Save confusion matrices as heatmap plots (PNG and PDF) in DATA/.
    Four plots: best human, best council (experiment), best experiment individual, best bloom_tagging."""
    levels: List[str] = meta["levels_confusion"]
    confusions = meta["confusions"]
    levels_title = [lvl.title() for lvl in levels]

    plot_cats = ["human", "council", "experiment_llm", "bloom_tagging"]
    for cat in plot_cats:
        if cat not in confusions:
            continue
        entry = confusions[cat]
        model = entry["model"]
        mat = entry["matrix"]

        M = np.array([[mat[gt][pr] for pr in levels] for gt in levels])

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=M.max() if M.size else 1)

        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels_title, rotation=45, ha="right")
        ax.set_yticks(range(len(levels)))
        ax.set_yticklabels(levels_title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        title_label = pretty_label(model)
        # Title: only the part after the colon (e.g. "Council (qwen3-8b)")
        ax.set_title(title_label)

        vmax = M.max() if M.size else 1
        for i in range(len(levels)):
            for j in range(len(levels)):
                val = M[i, j]
                text_color = "white" if vmax > 0 and val > vmax / 2 else "black"
                ax.text(j, i, int(val), ha="center", va="center", color=text_color, fontsize=11)

        plt.colorbar(im, ax=ax, label="Count")
        plt.tight_layout()

        base = DATA_DIR / f"confusion_best_{cat}"
        for ext in ("png", "pdf"):
            out = base.with_suffix(f".{ext}")
            fig.savefig(out, dpi=150 if ext == "png" else None, bbox_inches="tight")
            print(f"Saved confusion plot: {out}")
        plt.close(fig)


def main() -> None:
    full = load_all_experiments()
    meta = compute_metrics(full)

    # Confusion matrix plots (best human / LLM / council)
    plot_confusion_matrices(meta)

    parts = [
        "% Auto-generated metrics tables. Requires:",
        "% \\usepackage{fontawesome5}",
        "% \\usepackage[table]{xcolor}",
        "",
        "% === Accuracy table ===",
        generate_accuracy_table(meta),
        "",
    ]

    OUTPUT_TEX.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote LaTeX tables to {OUTPUT_TEX}")


if __name__ == "__main__":
    main()

