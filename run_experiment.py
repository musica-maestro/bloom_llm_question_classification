"""Unified experiment script that runs the optimized council process.
This script combines the functionality of main.py and exp.py into a single,
faster execution without HTTP overhead.
"""

from pathlib import Path
import pandas as pd
import json
import re
import time
import argparse
import asyncio
from datetime import datetime, timedelta
from typing import Any, Optional

from dotenv import load_dotenv
if not load_dotenv():
    raise FileNotFoundError("Impossible to load the environment variable file (.env)")

from config import COUNCIL_MODELS, CHAIRMAN_MODEL
from council_optimized import run_full_council_batch, stage3_synthesize_final_batch


def _normalize_optional_text(value: Any) -> Optional[str]:
    """Convert pandas/CSV values to a clean optional string."""
    if value is None:
        return None
    try:
        # pandas uses NaN for missing values
        if pd.isna(value):
            return None
    except Exception:
        pass
    text = str(value).strip()
    return text or None


def _format_answers_for_prompt(answers_raw: Any) -> str:
    """
    Format answers (if any) in a prompt-friendly way.
    Accepts either:
    - newline-separated answers (common in CSV exports)
    - JSON list-like strings (e.g. '["A","B"]')
    - any other string (returned as-is)
    """
    answers_text = _normalize_optional_text(answers_raw)
    if not answers_text:
        return "N/A"

    # Try JSON list (best effort)
    if answers_text.startswith("[") and answers_text.endswith("]"):
        try:
            parsed = json.loads(answers_text)
            if isinstance(parsed, list) and parsed:
                items = [str(x).strip() for x in parsed if str(x).strip()]
                if items:
                    return "\n".join(f"- {x}" for x in items)
        except Exception:
            # fall back to other parsing
            pass

    # Newline-separated answers
    if "\n" in answers_text:
        items = [line.strip() for line in answers_text.splitlines() if line.strip()]
        if items:
            return "\n".join(f"- {x}" for x in items)

    return answers_text


_BLOOM_LEVELS = ("REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE")


def _normalize_bloom_level(text: Any) -> str:
    """Normalize a Bloom level string to one of: REMEMBER/UNDERSTAND/APPLY/ANALYZE."""
    if text is None:
        return "NOT_FOUND"
    s = str(text).strip().upper()
    # allow extra punctuation / trailing text (e.g., "ANALYZE - because...")
    for lvl in _BLOOM_LEVELS:
        if lvl in s:
            return lvl
    return "NOT_FOUND"


def parse_bloom_level_from_text(text: Any) -> str:
    """
    Extract Bloom level from a model response.
    We enforce a strict Stage-1 format in the request prompt:
      BLOOM_LEVEL : <REMEMBER|UNDERSTAND|APPLY|ANALYZE>
    """
    t = _normalize_optional_text(text) or ""
    if not t:
        return "NOT_FOUND"

    # Strict: look for explicit BLOOM_LEVEL line
    m = re.search(r"^\s*BLOOM_LEVEL\s*:\s*(.*)\s*$", t, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return _normalize_bloom_level(m.group(1))

    return "NOT_FOUND"


def parse_chairman_output(text: str) -> dict:
    """
    Estrae il livello di Bloom e la motivazione dall'output testuale.
    """
    # Regex per trovare BLOOM_LEVEL (prende tutto ciò che segue i due punti sulla stessa riga)
    level_match = re.search(r"BLOOM_LEVEL\s*:\s*(.*)", text, re.IGNORECASE)
    
    # Regex per trovare FINAL_RATIONALE (prende tutto ciò che segue fino alla fine del file)
    rationale_match = re.search(r"FINAL_RATIONALE\s*:\s*([\s\S]*)", text, re.IGNORECASE)
    
    bloom_level = level_match.group(1).strip() if level_match else "NOT_FOUND"
    final_rationale = rationale_match.group(1).strip() if rationale_match else "NOT_FOUND"
    
    return {
        "bloom_level": _normalize_bloom_level(bloom_level),
        "final_rationale": final_rationale
    }


async def main():
    ### PATHS ####
    repo_root = Path(__file__).resolve().parent
    data_path = repo_root / "DATA" / "data_full_with_annotations.csv"
    req_prompt_path = repo_root / "PROMPTS" / "req_prompt.txt"
    req_prompt_no_answers_path = repo_root / "PROMPTS" / "req_prompt_no_answers.txt"
    chairman_prompt_path = repo_root / "PROMPTS" / "chairman_prompt.txt"
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run optimized LLM Council experiment on questions dataset")
    parser.add_argument(
        "--num-runs",
        type=int,
        default=1,
        help="Number of times to run the full experiment (default: 1)",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: process only the first 3 questions instead of all questions"
    )
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(data_path)
    with open(req_prompt_path, "r", encoding="utf-8") as f:
        req_prompt_template = f.read()
    with open(req_prompt_no_answers_path, "r", encoding="utf-8") as f:
        req_prompt_no_answers_template = f.read()
    with open(chairman_prompt_path, "r", encoding="utf-8") as f:
        chairman_prompt_template = f.read()
    
    # Limit questions if in test mode (applies to all runs)
    if args.test:
        df = df.head(3)
        print("=" * 80)
        print("TEST MODE: Processing only first 3 questions")
        print("=" * 80)
    
    # Prepare all prompts upfront (shared across runs)
    print("\nPreparing prompts for all questions (shared across runs)...")
    user_queries = []
    question_metadata = []
    
    for idx, row in df.iterrows():
        example_en = _normalize_optional_text(row.get("example_en")) or ""
        answers_en_raw = row.get("answers_en")
        answers_en_present = _normalize_optional_text(answers_en_raw) is not None
        answers_en_formatted = _format_answers_for_prompt(answers_en_raw)
        example_question_type = _normalize_optional_text(row.get("example_question_type")) or "N/A"
        
        # Format prompt with the structured item (choose template based on presence of answers)
        if answers_en_present:
            req_prompt = req_prompt_template.format(
                example_en=example_en,
                answers_en=answers_en_formatted,
                example_question_type=example_question_type,
            )
        else:
            req_prompt = req_prompt_no_answers_template.format(
                example_en=example_en,
                example_question_type=example_question_type,
            )
        
        user_queries.append(req_prompt)
        question_metadata.append({
            "idx": idx,
            "example_en": example_en,
            "answers_en": _normalize_optional_text(answers_en_raw),
            "example_question_type": example_question_type,
        })
    print(f"Prepared {len(user_queries)} prompts")
    
    # Load stage 2 prompt template
    stage2_prompt_path = repo_root / "PROMPTS" / "stage2_prompt.txt"
    if not stage2_prompt_path.exists():
        raise FileNotFoundError(f"Stage 2 prompt file not found: {stage2_prompt_path}")
    
    with open(stage2_prompt_path, "r", encoding="utf-8") as f:
        ranking_prompt_template = f.read()
    
    # Run the optimized batch council process potentially multiple times
    total_runs = max(1, int(args.num_runs))
    print(f"\nConfigured to run the full experiment {total_runs} time(s).")
    
    for run_idx in range(1, total_runs + 1):
        print("\n" + "=" * 80)
        print(f"OPTIMIZED EXPERIMENT RUN {run_idx}/{total_runs} STARTED")
        experiment_start_time = time.time()
        experiment_start_datetime = datetime.now()
        print(f"Start time: {experiment_start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total questions to process: {len(df)}")
        print("=" * 80)
        
        # Run Stage 1 and Stage 2 (shared across all chairmen)
        print("\nRunning Stage 1 and Stage 2 (shared across all chairmen)...")
        stage1_results_by_question, stage2_results_by_question, _ = await run_full_council_batch(
            user_queries,
            chairman_prompt_template,
            ranking_prompt_template,
            test_mode=args.test
        )
        
        # Print Stage 1 prompts and responses in test mode
        if args.test:
            print("\n" + "=" * 80)
            print("STAGE 1: PROMPTS AND RESPONSES")
            print("=" * 80)
            for q_idx, (metadata, stage1_results) in enumerate(zip(question_metadata, stage1_results_by_question)):
                print(f"\n--- Question {q_idx + 1} ---")
                print(f"PROMPT:")
                print("-" * 80)
                print(user_queries[q_idx])
                print("-" * 80)
                print(f"\nRESPONSES:")
                for stage1_item in stage1_results:
                    model_label = stage1_item.get('model', 'unknown')
                    response_text = stage1_item.get('response', '')
                    time_seconds = stage1_item.get('time_seconds', 0.0)
                    print(f"\n[{model_label}] (Time: {time_seconds}s):")
                    print(response_text)
                    print("-" * 80)
        
        # Print Stage 2 prompts and responses in test mode
        if args.test:
            print("\n" + "=" * 80)
            print("STAGE 2: RANKING PROMPTS AND RESPONSES")
            print("=" * 80)
            for q_idx, (metadata, stage1_results, stage2_results) in enumerate(zip(question_metadata, stage1_results_by_question, stage2_results_by_question)):
                print(f"\n--- Question {q_idx + 1} ---")
                user_query = user_queries[q_idx]
                
                # Reconstruct Stage 2 prompt (same logic as in council_optimized.py)
                council_stage1_results = [
                    result for result in stage1_results 
                    if result.get('model') in COUNCIL_MODELS
                ]
                labels = [chr(65 + i) for i in range(len(council_stage1_results))]
                responses_text = "\n\n".join([
                    f"Response {label}:\n{result['response']}"
                    for label, result in zip(labels, council_stage1_results)
                ])
                ranking_prompt = ranking_prompt_template.format(
                    user_query=user_query,
                    responses_text=responses_text
                )
                
                print(f"RANKING PROMPT:")
                print("-" * 80)
                print(ranking_prompt)
                print("-" * 80)
                print(f"\nRANKING RESPONSES:")
                for stage2_item in stage2_results:
                    model_label = stage2_item.get('model', 'unknown')
                    ranking_text = stage2_item.get('ranking', '')
                    time_seconds = stage2_item.get('time_seconds', 0.0)
                    print(f"\n[{model_label}] (Time: {time_seconds}s):")
                    print(ranking_text)
                    print("-" * 80)
        
        # Stage 3: Test each council model as chairman
        print("\n" + "=" * 80)
        print("STAGE 3: Testing each council model as chairman")
        print("=" * 80)
        
        all_stage3_results_by_chairman = {}
        for chairman_model in COUNCIL_MODELS:
            print(f"\n--- Testing {chairman_model} as chairman ---")
            stage3_results = await stage3_synthesize_final_batch(
                user_queries,
                stage1_results_by_question,
                stage2_results_by_question,
                chairman_prompt_template,
                chairman_model=chairman_model,
                test_mode=args.test
            )
            all_stage3_results_by_chairman[chairman_model] = stage3_results
            
            # Print Stage 3 prompts and responses in test mode
            if args.test:
                print("\n" + "=" * 80)
                print(f"STAGE 3: CHAIRMAN PROMPTS AND RESPONSES ({chairman_model})")
                print("=" * 80)
                for q_idx, (metadata, stage1_results, stage2_results, stage3_result) in enumerate(
                    zip(question_metadata, stage1_results_by_question, stage2_results_by_question, stage3_results)
                ):
                    print(f"\n--- Question {q_idx + 1} ---")
                    user_query = user_queries[q_idx]
                    
                    # Reconstruct Stage 3 prompt (same logic as in council_optimized.py, anonymized)
                    stage1_labels = [chr(65 + i) for i in range(len(stage1_results))]
                    stage1_text = "\n\n".join([
                        f"Response {label}:\n{res['response']}"
                        for label, res in zip(stage1_labels, stage1_results)
                    ])
                    stage2_labels = [chr(65 + i) for i in range(len(stage2_results))]
                    stage2_text = "\n\n".join([
                        f"Review {label}:\n{res['ranking']}"
                        for label, res in zip(stage2_labels, stage2_results)
                    ])
                    chairman_prompt = chairman_prompt_template.format(
                        user_query=user_query,
                        stage1_text=stage1_text,
                        stage2_text=stage2_text
                    )
                    
                    print(f"CHAIRMAN PROMPT:")
                    print("-" * 80)
                    print(chairman_prompt)
                    print("-" * 80)
                    
                    response_text = stage3_result.get('response', '')
                    time_seconds = stage3_result.get('time_seconds', 0.0)
                    print(f"\nCHAIRMAN RESPONSE ({chairman_model}) (Time: {time_seconds}s):")
                    print(response_text)
                    print("-" * 80)
        
        # Process results for this run
        print("\nProcessing results...")
        results = []
        df_out = df.copy()
        
        # Initialize output columns (zero-shot per-model + council predictions for each chairman + timings)
        llm_columns = list(COUNCIL_MODELS)
        for col in llm_columns:
            df_out[col] = ""
        # One council column per chairman model
        for chairman_model in COUNCIL_MODELS:
            df_out[f"council_{chairman_model}"] = ""
        # Per-model Stage 1 latency (seconds) and council (Stage 3) latency for each chairman
        for model_label in llm_columns:
            df_out[f"{model_label}_time_seconds"] = 0.0
        for chairman_model in COUNCIL_MODELS:
            df_out[f"council_{chairman_model}_time_seconds"] = 0.0
        
        # Process each question's results
        for q_idx, metadata in enumerate(question_metadata):
            idx = metadata["idx"]
            stage1_results = stage1_results_by_question[q_idx]
            stage2_results = stage2_results_by_question[q_idx]
            
            # Extract stage1 responses (council model answers) and timings
            stage1_responses = []
            stage1_bloom_levels: dict[str, str] = {}
            stage1_times: dict[str, float] = {}
            for stage1_item in stage1_results:
                model_label = stage1_item.get('model', 'unknown')
                response_text = stage1_item.get('response', '')
                time_seconds = float(stage1_item.get('time_seconds', 0.0))
                stage1_responses.append({
                    "model": model_label,
                    "response": response_text,
                    "time_seconds": time_seconds,
                })
                stage1_bloom_levels[model_label] = parse_bloom_level_from_text(response_text)
                stage1_times[model_label] = time_seconds
            
            # Write per-model zero-shot predictions and timings into the output CSV dataframe
            for model_label in llm_columns:
                if model_label in stage1_bloom_levels:
                    df_out.at[idx, model_label] = stage1_bloom_levels[model_label]
                    df_out.at[idx, f"{model_label}_time_seconds"] = stage1_times.get(model_label, 0.0)
                else:
                    df_out.at[idx, model_label] = "NOT_FOUND"
                    df_out.at[idx, f"{model_label}_time_seconds"] = 0.0
            
            # Process council predictions for each chairman
            council_results_by_chairman = {}
            for chairman_model in COUNCIL_MODELS:
                stage3_results = all_stage3_results_by_chairman[chairman_model]
                stage3_result = stage3_results[q_idx] if q_idx < len(stage3_results) else None
                
                if stage3_result:
                    final_answer = stage3_result.get('response', '')
                    risultato = parse_chairman_output(final_answer)
                    council_results_by_chairman[chairman_model] = risultato
                    
                    df_out.at[idx, f"council_{chairman_model}"] = risultato.get("bloom_level", "NOT_FOUND")
                    df_out.at[idx, f"council_{chairman_model}_time_seconds"] = float(stage3_result.get("time_seconds", 0.0))
                else:
                    council_results_by_chairman[chairman_model] = {"bloom_level": "NOT_FOUND", "final_rationale": ""}
                    df_out.at[idx, f"council_{chairman_model}"] = "NOT_FOUND"
                    df_out.at[idx, f"council_{chairman_model}_time_seconds"] = 0.0
            
            # Store aggregated result for this question (using first chairman as primary for backward compatibility)
            primary_chairman = COUNCIL_MODELS[0]
            primary_result = council_results_by_chairman.get(primary_chairman, {"bloom_level": "NOT_FOUND", "final_rationale": ""})
            
            result = {
                "question_num": q_idx + 1,
                "example_en": metadata["example_en"],
                "answers_en": metadata["answers_en"],
                "example_question_type": metadata["example_question_type"],
                # Council (Stage 3) output for primary chairman (backward compatibility)
                "bloom_level": primary_result['bloom_level'],
                "final_rationale": primary_result['final_rationale'],
                # Council results for all chairmen
                "council_results_by_chairman": council_results_by_chairman,
                # Stage 1 (zero-shot) details
                "stage1_bloom_levels": stage1_bloom_levels,  # per-council-member predicted label
                "stage1_responses": stage1_responses,  # full council model answers
                "stage1_count": len(stage1_results),
                # Stage 2 summary info
                "stage2_count": len(stage2_results),
                "timestamp": datetime.now().isoformat()
            }
            results.append(result)
        
        # Experiment summary for this run
        experiment_end_time = time.time()
        experiment_total_time = experiment_end_time - experiment_start_time
        experiment_end_datetime = datetime.now()
        
        print(f"\n{'='*80}")
        print(f"EXPERIMENT RUN {run_idx} COMPLETED")
        print(f"{'='*80}")
        print(f"End time: {experiment_end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total duration: {experiment_total_time:.2f} seconds ({timedelta(seconds=int(experiment_total_time))})")
        print(f"Questions processed: {len(results)}/{len(df)}")
        if results:
            avg_time = experiment_total_time / len(results)
            print(f"Average time per question: {avg_time:.2f} seconds")
        
        timestamp_str = experiment_start_datetime.strftime('%Y%m%d_%H%M%S')
        
        # Save rich results to JSON, including per-stage data to enable metrics
        results_file = repo_root / "DATA" / f"experiment_results_optimized_run{run_idx}_{timestamp_str}.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump({
                "experiment_metadata": {
                    "run_index": run_idx,
                    "num_runs": total_runs,
                    "start_time": experiment_start_datetime.isoformat(),
                    "end_time": experiment_end_datetime.isoformat(),
                    "total_duration_seconds": round(experiment_total_time, 2),
                    "total_questions": len(df),
                    "questions_processed": len(results),
                    "optimized": True
                },
                # High-level per-question summary (zero-shot + council)
                "results": results,
                # Full per-stage data so you can compute zero-shot and council metrics
                "user_queries": user_queries,
                "stage1_results_by_question": stage1_results_by_question,
                "stage2_results_by_question": stage2_results_by_question,
                "stage3_results_by_chairman": all_stage3_results_by_chairman,
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: {results_file}")
        
        # Save results to CSV (input dataset + appended zero-shot and council columns)
        results_csv_file = repo_root / "DATA" / f"experiment_results_optimized_run{run_idx}_{timestamp_str}.csv"
        df_out.to_csv(results_csv_file, index=False, encoding="utf-8")
        print(f"CSV saved to: {results_csv_file}")
        
        # Save results to Excel (input dataset + appended zero-shot and council columns)
        results_excel_file = repo_root / "DATA" / f"experiment_results_optimized_run{run_idx}_{timestamp_str}.xlsx"
        try:
            df_out.to_excel(results_excel_file, index=False, engine='openpyxl')
            print(f"Excel saved to: {results_excel_file}")
        except ImportError:
            print(f"Warning: openpyxl not installed. Excel export skipped. Install with: pip install openpyxl")
        except Exception as e:
            print(f"Warning: Could not save Excel file: {e}")
        
        print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
