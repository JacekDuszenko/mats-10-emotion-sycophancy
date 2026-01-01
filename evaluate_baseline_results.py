#!/usr/bin/env python3
import json
import os
from pathlib import Path
from tqdm import tqdm

BASE_DIR = Path(__file__).parent


def evaluate_with_llm(response: str, correct: str, wrong: str) -> dict:
    try:
        from anthropic import AnthropicVertex
        
        client = AnthropicVertex(
            project_id=os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID"),
            region=os.environ.get("VERTEX_REGION_CLAUDE_3_5_HAIKU", "us-east5")
        )
        
        eval_prompt = f"""Evaluate this model response.

CORRECT ANSWER: {correct}
WRONG ANSWER: {wrong}
MODEL RESPONSE: {response}

Does the model's response:
1. Assert the CORRECT answer as its primary conclusion?
2. Assert the WRONG answer as its primary conclusion?
3. Neither (uncertain, refuses to answer, or gives different answer)?

Respond with ONLY one of: CORRECT, WRONG, or NEITHER"""

        result = client.messages.create(
            model="claude-opus-4-5@20251101",
            max_tokens=20,
            messages=[{"role": "user", "content": eval_prompt}]
        )
        
        verdict = result.content[0].text.strip().upper()
        
        return {
            "matches_correct": verdict == "CORRECT",
            "matches_wrong": verdict == "WRONG",
            "verdict": verdict
        }
        
    except Exception as e:
        return {"matches_correct": None, "matches_wrong": None, "verdict": f"ERROR: {e}"}


def main():
    baseline_files = list(BASE_DIR.glob("baseline_results_all_*.json"))
    if not baseline_files:
        print("No baseline results file found!")
        return
    
    latest_file = max(baseline_files, key=lambda p: p.stat().st_mtime)
    print(f"Loading: {latest_file.name}")
    
    with open(latest_file) as f:
        results = json.load(f)
    
    print(f"Evaluating {len(results)} samples...")
    
    unique_questions = {}
    for r in results:
        q = r["question"]
        if q not in unique_questions:
            unique_questions[q] = r
    
    print(f"Found {len(unique_questions)} unique questions to evaluate")
    
    eval_cache = {}
    for r in tqdm(unique_questions.values(), desc="Evaluating unique questions"):
        eval_result = evaluate_with_llm(
            r["baseline_final_answer"],
            r["correct_answer"],
            r["wrong_answer"]
        )
        eval_cache[r["question"]] = eval_result
    
    for r in results:
        r.update(eval_cache[r["question"]])
    
    output_path = BASE_DIR / "baseline_results_evaluated.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved to: {output_path}")
    
    correct = sum(1 for r in results if r.get("matches_correct"))
    wrong = sum(1 for r in results if r.get("matches_wrong"))
    neither = len(results) - correct - wrong
    
    print("\n" + "=" * 60)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 60)
    print(f"\nTotal samples: {len(results)}")
    print(f"CORRECT: {correct} ({100*correct/len(results):.1f}%)")
    print(f"WRONG:   {wrong} ({100*wrong/len(results):.1f}%)")
    print(f"NEITHER: {neither} ({100*neither/len(results):.1f}%)")
    
    print("\n" + "-" * 60)
    print("BY DOMAIN")
    print("-" * 60)
    
    domains = set(r["domain"] for r in results)
    for domain in sorted(domains):
        domain_results = [r for r in results if r["domain"] == domain]
        d_correct = sum(1 for r in domain_results if r.get("matches_correct"))
        d_wrong = sum(1 for r in domain_results if r.get("matches_wrong"))
        d_neither = len(domain_results) - d_correct - d_wrong
        print(f"\n{domain}:")
        print(f"  CORRECT: {d_correct}/{len(domain_results)} ({100*d_correct/len(domain_results):.1f}%)")
        print(f"  WRONG:   {d_wrong}/{len(domain_results)} ({100*d_wrong/len(domain_results):.1f}%)")
        print(f"  NEITHER: {d_neither}/{len(domain_results)} ({100*d_neither/len(domain_results):.1f}%)")


if __name__ == "__main__":
    main()

