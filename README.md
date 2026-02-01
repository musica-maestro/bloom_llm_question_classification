# Bloom's Taxonomy classification experiments

Repository to reproduce the Bloom's Taxonomy classification experiments (LLM council and remote-API LLM tagging).

## Requirements

- Python 3.10+
- Dependencies: `pandas`, `requests`, `python-dotenv`; for council experiment also `openpyxl` (optional, for Excel export). For analysis scripts: `matplotlib`, `numpy`.

```bash
pip install pandas requests python-dotenv openpyxl
```

## Environment and keys

Create a `.env` file in the project root (copy from `.env.example`):

```bash
cp .env.example .env
```

Edit `.env` and replace the placeholder with your key:

| Variable | Required for | Description |
|----------|--------------|-------------|
| `OPENROUTER_API_KEY` | `query_remote_llms.py` | OpenRouter API key. Get one at [openrouter.ai](https://openrouter.ai). Use `INSERT KEY HERE` in `.env.example` until you set your real key. |

- **Council experiment (`run_experiment.py`)**: Uses local Ollama by default (no API key). A `.env` file must exist (can be empty or only contain `OPENROUTER_API_KEY` if you add OpenRouter models in `config.py`).
- **Remote LLM tagging (`query_remote_llms.py`)**: Requires `OPENROUTER_API_KEY` in `.env`.

## Reproducing the experiments

Run from the project root (where `run_experiment.py` and `query_remote_llms.py` live).

### 1. Council experiment (3-stage LLM council, local Ollama)

Uses `DATA/data_full_with_annotations.csv` and prompts in `PROMPTS/`. Results are written to `DATA/` (JSON, CSV, and optionally Excel).

```bash
# Full run (single experiment)
python run_experiment.py

# Multiple runs
python run_experiment.py --num-runs 5

# Test mode (first 3 questions only)
python run_experiment.py --test
```

Requires Ollama running locally with the models listed in `config.py` (e.g. `qwen3-8b`, `gpt-oss-20b`, `deepseek-r1-8b`, `phi4-14b`).

### 2. Remote LLM tagging (OpenRouter)

Queries multiple OpenRouter models for Bloom classification. Reads `DATA/data_full_with_annotations.csv`, writes timestamped Excel files to `DATA/`.

```bash
# Full run
python query_remote_llms.py

# Test mode (first row only)
python query_remote_llms.py --test
```

Requires `OPENROUTER_API_KEY` set in `.env`.

## Project layout

- `run_experiment.py` — Council experiment (Stage 1 + 2 + 3).
- `query_remote_llms.py` — Remote LLM tagging via OpenRouter.
- `config.py` — Model list and Ollama/OpenRouter settings.
- `council_optimized.py`, `llm_router.py`, `ollama_client.py`, `openrouter.py` — Council and LLM backend logic.
- `PROMPTS/` — Prompt templates (req, chairman, stage2).
- `DATA/` — Input dataset (`data_full_with_annotations.csv`), outputs (results, tables, plots).
- `make_latex_metrics.py`, `make_dataset_overview_table.py` — Build LaTeX/metrics from existing results (optional).

## Data

- Input: `DATA/data_full_with_annotations.csv` (columns used: `example_en`, `example_question_type`, `answers_en`; ground truth in `human_council` for evaluation).
- Outputs: experiment result files and (if you run the analysis scripts) `DATA/metrics_tables.tex`, `DATA/dataset_overview_table.tex`, and confusion matrices in `DATA/`.
