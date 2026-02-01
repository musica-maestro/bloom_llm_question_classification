"""Optimized 3-stage LLM Council orchestration with batch processing per model.
Stage 1: For each model, process all questions sequentially.
Stage 2: For each model, process all questions sequentially.
Stage 3: Process all questions sequentially.
"""

from typing import List, Dict, Any, Tuple, Optional, Callable
import time
from datetime import timedelta
from config import COUNCIL_MODELS, CHAIRMAN_MODEL
from llm_router import query_model, query_models_parallel


def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """
    Parse the FINAL RANKING section from the model's response.

    Args:
        ranking_text: The full text response from the model

    Returns:
        List of response labels in ranked order
    """
    import re

    # Look for "FINAL RANKING:" section
    if "FINAL RANKING:" in ranking_text:
        # Extract everything after "FINAL RANKING:"
        parts = ranking_text.split("FINAL RANKING:")
        if len(parts) >= 2:
            ranking_section = parts[1]
            # Try to extract numbered list format (e.g., "1. Response A")
            # This pattern looks for: number, period, optional space, "Response X"
            numbered_matches = re.findall(r'\d+\.\s*Response [A-Z]', ranking_section)
            if numbered_matches:
                # Extract just the "Response X" part
                return [re.search(r'Response [A-Z]', m).group() for m in numbered_matches]

            # Fallback: Extract all "Response X" patterns in order
            matches = re.findall(r'Response [A-Z]', ranking_section)
            return matches

    # Fallback: try to find any "Response X" patterns in order
    matches = re.findall(r'Response [A-Z]', ranking_text)
    return matches


# STAGE 1 - Batch processing per model
async def stage1_collect_responses_batch(
    user_queries: List[str],
    model: str,
    test_mode: bool = False,
    debug: bool = False
) -> List[Dict[str, Any]]:
    """
    Stage 1: Process all questions for a single model sequentially.
    This keeps the model "warm" and avoids context switching overhead.

    Args:
        user_queries: List of user questions
        model: Model label to use

    Returns:
        List of dicts with 'question_idx', 'model', and 'response' keys
    """
    print(f"---- STAGE 1: Processing {len(user_queries)} questions with {model} ----")
    
    stage1_results = []
    stage_start_time = time.time()
    question_times = []
    
    for idx, user_query in enumerate(user_queries):
        question_start_time = time.time()
        prompt_size = len(user_query)
        messages = [{"role": "user", "content": user_query}]
        response = await query_model(model, messages, debug=debug)
        question_elapsed = time.time() - question_start_time
        question_times.append(question_elapsed)
        
        if response is not None:
            response_text = response.get('content', '')
            response_size = len(response_text)
            stage1_results.append({
                "question_idx": idx,
                "model": model,
                "response": response_text,
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": response_size
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s, input: {prompt_size//1024}KB, output: {response_size//1024}KB)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s)")
        else:
            stage1_results.append({
                "question_idx": idx,
                "model": model,
                "response": "",
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": 0
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s, input: {prompt_size//1024}KB)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s)")
    
    stage_total_time = time.time() - stage_start_time
    avg_time = sum(question_times) / len(question_times) if question_times else 0
    print(f"  Stage 1 [{model}] completed: {len(user_queries)} questions in {stage_total_time:.1f}s (avg: {avg_time:.1f}s/question)")
    
    return stage1_results


# STAGE 2 - Batch processing per model
async def stage2_collect_rankings_batch(
    user_queries: List[str],
    stage1_results_by_question: List[List[Dict[str, Any]]],
    model: str,
    ranking_prompt_template: str,
    test_mode: bool = False,
    debug: bool = False,
    save_callback: Optional[Callable[[List[Dict[str, Any]], str, int], None]] = None
) -> List[Dict[str, Any]]:
    """
    Stage 2: Process all questions for a single model sequentially.
    Each model ranks the anonymized responses from Stage 1.

    Args:
        user_queries: List of user questions
        stage1_results_by_question: List of Stage 1 results for each question
        model: Model label to use
        ranking_prompt_template: Template string for the ranking prompt with {user_query} and {responses_text} placeholders
        save_callback: Optional callback function to save progress after each response

    Returns:
        List of dicts with 'question_idx', 'model', 'ranking', and 'parsed_ranking' keys
    """
    print(f"---- STAGE 2: Processing {len(user_queries)} questions with {model} ----")
    
    stage2_results = []
    stage_start_time = time.time()
    question_times = []
    
    for idx, (user_query, stage1_results) in enumerate(zip(user_queries, stage1_results_by_question)):
        question_start_time = time.time()
        
        # Filter Stage 1 results to only include council models
        # Stage 2 should only evaluate responses from the selected council models
        council_stage1_results = [
            result for result in stage1_results 
            if result.get('model') in COUNCIL_MODELS
        ]
        
        if not council_stage1_results:
            print(f"  Warning: Question {idx + 1} has no council model responses to rank")
            stage2_results.append({
                "question_idx": idx,
                "model": model,
                "ranking": "",
                "parsed_ranking": [],
                "time_seconds": 0,
                "prompt_size_chars": 0,
                "response_size_chars": 0,
                "num_responses_ranked": 0
            })
            continue
        
        # Create anonymized labels for responses (Response A, Response B, etc.)
        labels = [chr(65 + i) for i in range(len(council_stage1_results))]  # A, B, C, ...
        
        # Build the ranking prompt using the template
        responses_text = "\n\n".join([
            f"Response {label}:\n{result['response']}"
            for label, result in zip(labels, council_stage1_results)
        ])
        
        ranking_prompt = ranking_prompt_template.format(
            user_query=user_query,
            responses_text=responses_text
        )
        
        # Calculate metrics for logging
        prompt_size = len(ranking_prompt)
        num_responses = len(council_stage1_results)
        
        # Don't print prompt in debug mode - user requested no prompt printing
        messages = [{"role": "user", "content": ranking_prompt}]
        response = await query_model(model, messages, debug=False)  # Always False to avoid printing prompt
        question_elapsed = time.time() - question_start_time
        question_times.append(question_elapsed)
        
        if response is not None:
            full_text = response.get('content', '')
            response_size = len(full_text)
            parsed = parse_ranking_from_text(full_text)
            stage2_results.append({
                "question_idx": idx,
                "model": model,
                "ranking": full_text,
                "parsed_ranking": parsed,
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": response_size,
                "num_responses_ranked": num_responses
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s, input: {prompt_size//1024}KB, output: {response_size//1024}KB, {num_responses} responses)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s)")
            
            # Save progress after each successful response
            if save_callback:
                save_callback(stage2_results, model, idx)
        else:
            stage2_results.append({
                "question_idx": idx,
                "model": model,
                "ranking": "",
                "parsed_ranking": [],
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": 0,
                "num_responses_ranked": num_responses
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s, input: {prompt_size//1024}KB)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s)")
            
            # Save progress even on failure
            if save_callback:
                save_callback(stage2_results, model, idx)
    
    stage_total_time = time.time() - stage_start_time
    avg_time = sum(question_times) / len(question_times) if question_times else 0
    max_time = max(question_times) if question_times else 0
    min_time = min(question_times) if question_times else 0
    print(f"  Stage 2 [{model}] completed: {len(user_queries)} questions in {stage_total_time:.1f}s")
    print(f"    Time stats - avg: {avg_time:.1f}s, min: {min_time:.1f}s, max: {max_time:.1f}s")
    
    return stage2_results


# STAGE 3 - Sequential processing
async def stage3_synthesize_final_batch(
    user_queries: List[str],
    stage1_results_by_question: List[List[Dict[str, Any]]],
    stage2_results_by_question: List[List[Dict[str, Any]]],
    chairman_prompt_template: str,
    chairman_model: str = None,
    test_mode: bool = False,
    debug: bool = False
) -> List[Dict[str, Any]]:
    """
    Stage 3: Process all questions sequentially with the chairman model.

    Args:
        user_queries: List of user questions
        stage1_results_by_question: List of Stage 1 results for each question
        stage2_results_by_question: List of Stage 2 results for each question
        chairman_prompt_template: Template for chairman prompt
        chairman_model: Model to use as chairman (defaults to CHAIRMAN_MODEL from config)

    Returns:
        List of dicts with 'question_idx', 'model', and 'response' keys
    """
    if chairman_model is None:
        chairman_model = CHAIRMAN_MODEL
    print(f"---- STAGE 3: Processing {len(user_queries)} questions with {chairman_model} ----")
    
    stage3_results = []
    stage_start_time = time.time()
    question_times = []
    
    for idx, (user_query, stage1_results, stage2_results) in enumerate(
        zip(user_queries, stage1_results_by_question, stage2_results_by_question)
    ):
        question_start_time = time.time()
        
        # Prepare formatted strings from previous results (anonymous: no model names to avoid self-bias)
        # Stage 1: Same anonymous labels as in Stage 2 (Response A, B, C, ...)
        stage1_labels = [chr(65 + i) for i in range(len(stage1_results))]
        stage1_text = "\n\n".join([
            f"Response {label}:\n{res['response']}"
            for label, res in zip(stage1_labels, stage1_results)
        ])
        
        # Stage 2: Anonymous reviewer labels (Review A, B, C, ...) so chairman cannot bias toward own ranking
        stage2_labels = [chr(65 + i) for i in range(len(stage2_results))]
        stage2_text = "\n\n".join([
            f"Review {label}:\n{res['ranking']}"
            for label, res in zip(stage2_labels, stage2_results)
        ])
        
        # Fill the template
        try:
            final_prompt = chairman_prompt_template.format(
                user_query=user_query,
                stage1_text=stage1_text,
                stage2_text=stage2_text
            )
            prompt_size = len(final_prompt)
        except KeyError as e:
            print(f"  Question {idx + 1}/{len(user_queries)}: ✗ Error in prompt formatting: {e}")
            stage3_results.append({
                "question_idx": idx,
                "model": chairman_model,
                "response": "Error in prompt formatting.",
                "time_seconds": 0
            })
            continue
        
        # Query the chairman model
        messages = [{"role": "user", "content": final_prompt}]
        response = await query_model(chairman_model, messages, debug=debug)
        question_elapsed = time.time() - question_start_time
        question_times.append(question_elapsed)
        
        if response is None:
            stage3_results.append({
                "question_idx": idx,
                "model": chairman_model,
                "response": "Error: Unable to generate final synthesis.",
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": 0
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s, input: {prompt_size//1024}KB)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✗ (failed, {question_elapsed:.1f}s)")
        else:
            response_text = response.get('content', '')
            response_size = len(response_text)
            stage3_results.append({
                "question_idx": idx,
                "model": chairman_model,
                "response": response_text,
                "time_seconds": round(question_elapsed, 2),
                "prompt_size_chars": prompt_size,
                "response_size_chars": response_size
            })
            if test_mode:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s, input: {prompt_size//1024}KB, output: {response_size//1024}KB)")
            else:
                print(f"  Question {idx + 1}/{len(user_queries)}: ✓ ({question_elapsed:.1f}s)")
    
    stage_total_time = time.time() - stage_start_time
    avg_time = sum(question_times) / len(question_times) if question_times else 0
    print(f"  Stage 3 [{chairman_model}] completed: {len(user_queries)} questions in {stage_total_time:.1f}s (avg: {avg_time:.1f}s/question)")
    
    return stage3_results


async def run_full_council_batch(
    user_queries: List[str],
    chairman_prompt: str,
    ranking_prompt_template: str,
    test_mode: bool = False,
    debug: bool = False
) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """
    Run the complete 3-stage council process optimized for batch processing.

    Args:
        user_queries: List of user questions
        chairman_prompt: Chairman prompt template

    Returns:
        Tuple of (stage1_results_by_question, stage2_results_by_question, stage3_results)
    """
    print("=" * 80)
    print("STARTING OPTIMIZED BATCH COUNCIL PROCESS")
    print(f"Total questions: {len(user_queries)}")
    print(f"Council models: {COUNCIL_MODELS}")
    print("=" * 80)
    
    # Stage 1: For each model, process all questions
    all_stage1_results = []
    for model in COUNCIL_MODELS:
        model_results = await stage1_collect_responses_batch(user_queries, model, test_mode, debug)
        all_stage1_results.append(model_results)
    
    # Reorganize: group by question instead of by model
    stage1_results_by_question = []
    for q_idx in range(len(user_queries)):
        question_results = []
        for model_idx, model in enumerate(COUNCIL_MODELS):
            # Each all_stage1_results[model_idx] contains results for all questions from that model
            # Find the result for this specific question
            for result in all_stage1_results[model_idx]:
                if result['question_idx'] == q_idx:
                    question_results.append(result)
                    break
        stage1_results_by_question.append(question_results)
    
    # Stage 2: For each model, process all questions
    all_stage2_results = []
    for model in COUNCIL_MODELS:
        model_results = await stage2_collect_rankings_batch(
            user_queries, 
            stage1_results_by_question, 
            model,
            ranking_prompt_template,  # Pass prompt template
            test_mode,
            debug
        )
        all_stage2_results.append(model_results)
    
    # Reorganize: group by question instead of by model
    stage2_results_by_question = []
    for q_idx in range(len(user_queries)):
        question_results = []
        for model_idx, model in enumerate(COUNCIL_MODELS):
            # Each all_stage2_results[model_idx] contains results for all questions from that model
            # Find the result for this specific question
            for result in all_stage2_results[model_idx]:
                if result['question_idx'] == q_idx:
                    question_results.append(result)
                    break
        stage2_results_by_question.append(question_results)
    
    # Stage 3: Process all questions sequentially with default chairman
    stage3_results = await stage3_synthesize_final_batch(
        user_queries,
        stage1_results_by_question,
        stage2_results_by_question,
        chairman_prompt,
        chairman_model=None,  # Uses CHAIRMAN_MODEL from config
        test_mode=test_mode,
        debug=debug
    )
    
    # Ensure stage3_results are sorted by question_idx (they should be, but safety check)
    stage3_results.sort(key=lambda x: x.get('question_idx', 0))
    
    # Print timing summary only in test mode
    print("=" * 80)
    print("BATCH COUNCIL PROCESS COMPLETED")
    print("=" * 80)
    
    if test_mode:
        # Calculate and display timing statistics
        print("\nTIMING SUMMARY:")
        print("-" * 80)
    
        # Stage 1 timing by model
        print("\nStage 1 (Individual Responses):")
        for model in COUNCIL_MODELS:
            model_times = []
            model_prompt_sizes = []
            model_response_sizes = []
            for question_results in stage1_results_by_question:
                for result in question_results:
                    if result.get('model') == model and 'time_seconds' in result:
                        model_times.append(result['time_seconds'])
                        if 'prompt_size_chars' in result:
                            model_prompt_sizes.append(result['prompt_size_chars'])
                        if 'response_size_chars' in result:
                            model_response_sizes.append(result['response_size_chars'])
            if model_times:
                total = sum(model_times)
                avg = total / len(model_times)
                max_time = max(model_times)
                avg_prompt = sum(model_prompt_sizes) / len(model_prompt_sizes) if model_prompt_sizes else 0
                avg_response = sum(model_response_sizes) / len(model_response_sizes) if model_response_sizes else 0
                print(f"  {model}: {len(model_times)} questions, total: {total:.1f}s, avg: {avg:.1f}s, max: {max_time:.1f}s")
                print(f"    Avg input: {avg_prompt/1024:.1f}KB, Avg output: {avg_response/1024:.1f}KB")
    
        # Stage 2 timing by model
        print("\nStage 2 (Rankings):")
        for model in COUNCIL_MODELS:
            model_times = []
            model_prompt_sizes = []
            model_response_sizes = []
            for question_results in stage2_results_by_question:
                for result in question_results:
                    if result.get('model') == model and 'time_seconds' in result:
                        model_times.append(result['time_seconds'])
                        if 'prompt_size_chars' in result:
                            model_prompt_sizes.append(result['prompt_size_chars'])
                        if 'response_size_chars' in result:
                            model_response_sizes.append(result['response_size_chars'])
            if model_times:
                total = sum(model_times)
                avg = total / len(model_times)
                max_time = max(model_times)
                avg_prompt_size = sum(model_prompt_sizes) / len(model_prompt_sizes) if model_prompt_sizes else 0
                avg_response_size = sum(model_response_sizes) / len(model_response_sizes) if model_response_sizes else 0
                print(f"  {model}: {len(model_times)} questions, total: {total:.1f}s, avg: {avg:.1f}s, max: {max_time:.1f}s")
                print(f"    Avg input: {avg_prompt_size/1024:.1f}KB, Avg output: {avg_response_size/1024:.1f}KB")
    
        # Stage 3 timing
        print("\nStage 3 (Chairman Synthesis):")
        stage3_times = [r.get('time_seconds', 0) for r in stage3_results if 'time_seconds' in r]
        stage3_prompt_sizes = [r.get('prompt_size_chars', 0) for r in stage3_results if 'prompt_size_chars' in r]
        stage3_response_sizes = [r.get('response_size_chars', 0) for r in stage3_results if 'response_size_chars' in r]
        if stage3_times:
            total = sum(stage3_times)
            avg = total / len(stage3_times)
            max_time = max(stage3_times)
            avg_prompt_size = sum(stage3_prompt_sizes) / len(stage3_prompt_sizes) if stage3_prompt_sizes else 0
            avg_response_size = sum(stage3_response_sizes) / len(stage3_response_sizes) if stage3_response_sizes else 0
            print(f"  {CHAIRMAN_MODEL}: {len(stage3_times)} questions, total: {total:.1f}s, avg: {avg:.1f}s, max: {max_time:.1f}s")
            print(f"    Avg input: {avg_prompt_size/1024:.1f}KB, Avg output: {avg_response_size/1024:.1f}KB")
        
        print("-" * 80)
    
    return stage1_results_by_question, stage2_results_by_question, stage3_results
