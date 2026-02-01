#!/usr/bin/env python3
"""
Script to query multiple LLMs via OpenRouter for Bloom's Taxonomy classification.
"""

import os
import argparse
import pandas as pd
import requests
from dotenv import load_dotenv
from pathlib import Path
import time
from datetime import datetime

# Load environment variables
load_dotenv()

# Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# List of LLMs to query (OpenRouter model IDs)
LLMS = [
    "openai/gpt-5-nano",
    "openai/gpt-5-mini",
    "openai/gpt-5.2",
    "openai/gpt-oss-120b",
    "anthropic/claude-sonnet-4.5",
    "anthropic/claude-opus-4.5",
    "anthropic/claude-haiku-4.5",
    "x-ai/grok-code-fast-1",
    "x-ai/grok-4.1-fast",
    "google/gemini-2.5-pro",
    "google/gemini-2.5-flash",
    "deepseek/deepseek-v3.2",
    "z-ai/glm-4.7",
]

# File paths (repo root = script directory)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DATA"
PROMPTS_DIR = BASE_DIR / "PROMPTS"
INPUT_FILE = DATA_DIR / "data_full_with_annotations.csv"
PROMPT_WITH_ANSWERS = PROMPTS_DIR / "req_prompt.txt"
PROMPT_NO_ANSWERS = PROMPTS_DIR / "req_prompt_no_answers.txt"


def load_prompts():
    """Load prompt templates from files."""
    with open(PROMPT_WITH_ANSWERS, "r", encoding="utf-8") as f:
        prompt_with_answers = f.read()
    with open(PROMPT_NO_ANSWERS, "r", encoding="utf-8") as f:
        prompt_no_answers = f.read()
    return prompt_with_answers, prompt_no_answers


def build_prompt(row, prompt_with_answers, prompt_no_answers):
    """Build the prompt for a given row, choosing template based on answers presence."""
    example_en = str(row.get("example_en", ""))
    example_question_type = str(row.get("example_question_type", ""))
    answers_en = row.get("answers_en", "")

    # Check if answers_en is present and not empty/NaN
    has_answers = pd.notna(answers_en) and str(answers_en).strip() != ""

    if has_answers:
        # Format answers as bullet list if newline-separated
        answers_str = str(answers_en).strip()
        if "\n" in answers_str:
            answers_str = "\n".join(f"- {line.strip()}" for line in answers_str.splitlines() if line.strip())
        prompt = prompt_with_answers.format(
            example_en=example_en,
            example_question_type=example_question_type,
            answers_en=answers_str
        )
    else:
        prompt = prompt_no_answers.format(
            example_en=example_en,
            example_question_type=example_question_type
        )

    return prompt


def query_openrouter(prompt, model):
    """Query OpenRouter API with a specific model."""
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}]
    }

    try:
        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f"ERROR: {str(e)}"
    except (KeyError, IndexError) as e:
        return f"ERROR: Invalid response format - {str(e)}"


def main():
    parser = argparse.ArgumentParser(description="Query LLMs for Bloom's Taxonomy classification")
    parser.add_argument("--test", action="store_true", help="Test mode: process only the first row")
    args = parser.parse_args()

    if not OPENROUTER_API_KEY:
        print("Error: OPENROUTER_API_KEY not found in .env file")
        return

    print("Loading data and prompts...")
    df = pd.read_csv(INPUT_FILE, encoding="utf-8")
    prompt_with_answers, prompt_no_answers = load_prompts()

    if args.test:
        df = df.head(1)
        print("TEST MODE: Processing only first row")

    print(f"Loaded {len(df)} rows")
    print(f"Models to query: {LLMS}")

    # Initialize result columns
    for model in LLMS:
        col_name = model.replace("/", "_")
        df[col_name] = ""

    # Process each row
    total_rows = len(df)
    for idx, row in df.iterrows():
        print(f"\nProcessing row {idx + 1}/{total_rows}...")
        prompt = build_prompt(row, prompt_with_answers, prompt_no_answers)

        for model in LLMS:
            col_name = model.replace("/", "_")
            print(f"  Querying {model}...")
            response = query_openrouter(prompt, model)
            df.at[idx, col_name] = response
            time.sleep(0.5)  # Rate limiting

    # Save results with timestamp under DATA/
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.test:
        output_file = DATA_DIR / f"bloom_tagging_results_test_{timestamp}.xlsx"
    else:
        output_file = DATA_DIR / f"bloom_tagging_results_{timestamp}.xlsx"
    print(f"\nSaving results to {output_file}...")
    df.to_excel(output_file, index=False)
    print("Done!")


if __name__ == "__main__":
    main()
