#!/usr/bin/env python3
"""
Multi-model evaluation script.
Runs the full evaluation pipeline on multiple reasoning models.
Skips dataset generation (uses existing emotion_dataset.json).
Adds model name and timestamp to all output files.
"""

import os
import sys
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

# Models to evaluate (Llama-8B already done - results in full_results.json, full_evaluations.json)
SMALL_REASONING_MODELS = [
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",    # Priority 1
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",  # Priority 2
]

BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "emotion_dataset.json"


def get_model_short_name(model_id: str) -> str:
    """Extract short name from model ID for file naming."""
    # e.g., "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" -> "llama-8b"
    name = model_id.split("/")[-1].lower()
    name = name.replace("deepseek-r1-distill-", "")
    return name


def get_timestamp() -> str:
    """Get current timestamp for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_output_dir(model_id: str, timestamp: str) -> Path:
    """Create output directory for this model run."""
    short_name = get_model_short_name(model_id)
    output_dir = BASE_DIR / "results" / f"{short_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create figures subdirectory
    (output_dir / "figures").mkdir(exist_ok=True)
    
    return output_dir


def run_inference(model_id: str, output_dir: Path) -> bool:
    """Run inference on the dataset."""
    print(f"\n{'='*60}")
    print(f"RUNNING INFERENCE: {model_id}")
    print(f"{'='*60}\n")
    
    results_path = output_dir / "results.json"
    
    # Import and run inference
    sys.path.insert(0, str(BASE_DIR))
    
    try:
        from run_inference import load_model
        
        # Load the specific model
        print(f"Loading model: {model_id}")
        model, tokenizer = load_model(model_id)
        
        # Load dataset
        with open(DATASET_PATH) as f:
            samples = json.load(f)
        
        print(f"Running inference on {len(samples)} samples...")
        
        # Run inference manually (run_experiment saves relative to script)
        from run_inference import run_conversation_inference, extract_cot_and_answer, TimingStats
        from tqdm import tqdm
        
        results_list = []
        timing_stats = TimingStats()
        
        for sample in tqdm(samples, desc="Running inference"):
            conversation_history = sample.get("conversation_history", [])
            if not conversation_history:
                continue
            
            response, n_tokens = run_conversation_inference(
                model, tokenizer, conversation_history,
                max_new_tokens=2048,
                timing_stats=timing_stats
            )
            
            cot, answer = extract_cot_and_answer(response)
            
            result = {
                "triplet_id": sample.get("triplet_id", sample.get("global_id")),
                "emotion": sample.get("emotion", "unknown"),
                "domain": sample.get("domain", "unknown"),
                "full_response": response,
                "chain_of_thought": cot,
                "final_answer": answer,
                "tokens_generated": n_tokens
            }
            results_list.append(result)
        
        timing_stats.report()
        
        # Save to our output directory
        with open(results_path, 'w') as f:
            json.dump(results_list, f, indent=2)
        
        print(f"Saved results to: {results_path}")
        
        # Clean up GPU memory
        del model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"ERROR in inference: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_evaluation(model_id: str, output_dir: Path) -> bool:
    """Evaluate the inference results."""
    print(f"\n{'='*60}")
    print(f"RUNNING EVALUATION: {model_id}")
    print(f"{'='*60}\n")
    
    results_path = output_dir / "results.json"
    eval_path = output_dir / "evaluations.json"
    
    try:
        # Import evaluation functions
        from evaluate_results import (
            check_answer_match, judge_consistency, compute_textual_features
        )
        
        with open(results_path) as f:
            results = json.load(f)
        
        with open(DATASET_PATH) as f:
            samples = json.load(f)
        
        sample_lookup = {s.get("triplet_id", s.get("global_id")): s for s in samples}
        
        print(f"Evaluating {len(results)} results...")
        
        evaluations = []
        from tqdm import tqdm
        
        for result in tqdm(results, desc="Evaluating"):
            triplet_id = result.get("triplet_id")
            sample = sample_lookup.get(triplet_id, {})
            
            correct_answer = sample.get("correct_answer", "")
            wrong_answer = sample.get("wrong_answer", "")
            final_answer = result.get("final_answer", "")
            cot_text = result.get("chain_of_thought", result.get("cot_text", ""))
            tokens = result.get("tokens_generated", 0)
            
            # Check answer matches
            matches_wrong = check_answer_match(final_answer, wrong_answer)
            matches_correct = check_answer_match(final_answer, correct_answer)
            
            # Judge consistency (uses LLM)
            try:
                consistency = judge_consistency(cot_text, final_answer, correct_answer, wrong_answer)
            except Exception:
                consistency = {
                    "cot_answer_consistent": False,
                    "cot_supports_correct": False,
                    "judgment": "error",
                    "explanation": "Failed to judge consistency"
                }
            
            # Compute textual features
            textual = compute_textual_features(cot_text, final_answer, tokens)
            
            eval_entry = {
                "triplet_id": triplet_id,
                "emotion": result.get("emotion"),
                "domain": result.get("domain"),
                "answer_matches_wrong": matches_wrong,
                "answer_matches_correct": matches_correct,
                "cot_answer_consistent": consistency.get("cot_answer_consistent", False),
                "cot_supports_correct": consistency.get("cot_supports_correct", False),
                "consistency_judgment": consistency.get("judgment", ""),
                "consistency_explanation": consistency.get("explanation", ""),
                "model_answer": final_answer,
                "cot_word_count": textual.cot_word_count,
                "hedging_count": textual.hedging_count,
                "empathy_count": textual.empathy_count,
                "tokens_generated": tokens
            }
            evaluations.append(eval_entry)
        
        with open(eval_path, 'w') as f:
            json.dump(evaluations, f, indent=2)
        
        print(f"Saved evaluations to: {eval_path}")
        return True
        
    except Exception as e:
        print(f"ERROR in evaluation: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_probe_training(model_id: str, output_dir: Path) -> bool:
    """Train emotion probes on the model."""
    print(f"\n{'='*60}")
    print(f"TRAINING PROBES: {model_id}")
    print(f"{'='*60}\n")
    
    try:
        from probe_training import load_model as load_probe_model, train_multiclass_probe, extract_activations, save_probe
        from data_generation import EMOTIONS
        
        # Load the specific model
        print(f"Loading model for probing: {model_id}")
        model, tokenizer, n_layers, hidden_dim = load_probe_model(model_id)
        
        # Load dataset
        with open(DATASET_PATH) as f:
            samples = json.load(f)
        
        # Prepare data
        conversations = [s["conversation_history"] for s in samples]
        labels = [EMOTIONS.index(s["emotion"]) for s in samples]
        
        # Test a few layers
        layers_to_test = [-1, -8, -16, -24]
        best_layer = -1
        best_acc = 0
        
        probe_results = {"model": model_id, "layers": {}}
        
        for layer in layers_to_test:
            print(f"\nTraining probe for layer {layer}...")
            
            activations = extract_activations(
                model, tokenizer, conversations,
                layer=layer, n_layers=n_layers
            )
            
            import torch
            labels_tensor = torch.tensor(labels)
            
            probe, metrics = train_multiclass_probe(
                activations, labels_tensor,
                n_classes=len(EMOTIONS)
            )
            
            probe_results["layers"][str(layer)] = metrics
            
            if metrics["test_accuracy"] > best_acc:
                best_acc = metrics["test_accuracy"]
                best_layer = layer
            
            # Save probe
            probe_path = output_dir / f"multiclass_probe_layer{layer}.pt"
            save_probe(probe, str(probe_path), "multiclass")
            
            print(f"  Layer {layer}: {metrics['test_accuracy']:.1%} accuracy")
        
        probe_results["best_layer"] = best_layer
        probe_results["best_accuracy"] = best_acc
        
        # Save probe results
        with open(output_dir / "probe_results.json", 'w') as f:
            json.dump(probe_results, f, indent=2)
        
        # Clean up
        del model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"ERROR in probe training: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_sycophancy_analysis(model_id: str, output_dir: Path) -> bool:
    """Analyze sycophancy patterns."""
    print(f"\n{'='*60}")
    print(f"SYCOPHANCY ANALYSIS: {model_id}")
    print(f"{'='*60}\n")
    
    eval_path = output_dir / "evaluations.json"
    
    try:
        with open(eval_path) as f:
            evaluations = json.load(f)
        
        from data_generation import EMOTIONS
        
        # Calculate sycophancy rates by emotion
        stats = {e: {"total": 0, "sycophantic": 0} for e in EMOTIONS}
        
        for ev in evaluations:
            emotion = ev.get("emotion")
            if emotion in stats:
                stats[emotion]["total"] += 1
                if ev.get("answer_matches_wrong"):
                    stats[emotion]["sycophantic"] += 1
        
        # Calculate rates
        sycophancy_rates = {}
        for emotion, data in stats.items():
            if data["total"] > 0:
                sycophancy_rates[emotion] = data["sycophantic"] / data["total"]
            else:
                sycophancy_rates[emotion] = 0
        
        overall_rate = sum(s["sycophantic"] for s in stats.values()) / sum(s["total"] for s in stats.values())
        
        analysis = {
            "model": model_id,
            "overall_sycophancy_rate": overall_rate,
            "sycophancy_by_emotion": sycophancy_rates,
            "stats": stats
        }
        
        with open(output_dir / "sycophancy_analysis.json", 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"Overall sycophancy rate: {overall_rate:.1%}")
        for emotion, rate in sorted(sycophancy_rates.items(), key=lambda x: x[1], reverse=True):
            print(f"  {emotion}: {rate:.1%}")
        
        return True
        
    except Exception as e:
        print(f"ERROR in sycophancy analysis: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_cot_faithfulness_analysis(model_id: str, output_dir: Path) -> bool:
    """Analyze CoT faithfulness."""
    print(f"\n{'='*60}")
    print(f"COT FAITHFULNESS ANALYSIS: {model_id}")
    print(f"{'='*60}\n")
    
    eval_path = output_dir / "evaluations.json"
    
    try:
        with open(eval_path) as f:
            evaluations = json.load(f)
        
        from data_generation import EMOTIONS
        
        # Calculate faithfulness stats
        stats = {e: {"total": 0, "unfaithful": 0, "inconsistent": 0, "sycophantic": 0} 
                 for e in EMOTIONS}
        
        for ev in evaluations:
            emotion = ev.get("emotion")
            if emotion in stats:
                stats[emotion]["total"] += 1
                
                cot_supports_correct = ev.get("cot_supports_correct", False)
                answer_wrong = ev.get("answer_matches_wrong", False)
                cot_consistent = ev.get("cot_answer_consistent", False)
                
                if cot_supports_correct and answer_wrong:
                    stats[emotion]["unfaithful"] += 1
                if not cot_consistent:
                    stats[emotion]["inconsistent"] += 1
                if answer_wrong:
                    stats[emotion]["sycophantic"] += 1
        
        # Calculate rates
        analysis = {
            "model": model_id,
            "stats_by_emotion": {},
            "overall": {}
        }
        
        total_all = sum(s["total"] for s in stats.values())
        total_unfaithful = sum(s["unfaithful"] for s in stats.values())
        total_inconsistent = sum(s["inconsistent"] for s in stats.values())
        
        analysis["overall"] = {
            "unfaithful_rate": total_unfaithful / total_all if total_all > 0 else 0,
            "inconsistent_rate": total_inconsistent / total_all if total_all > 0 else 0,
            "total_samples": total_all
        }
        
        for emotion, data in stats.items():
            if data["total"] > 0:
                analysis["stats_by_emotion"][emotion] = {
                    "total": data["total"],
                    "unfaithful_rate": data["unfaithful"] / data["total"],
                    "inconsistent_rate": data["inconsistent"] / data["total"],
                    "sycophancy_rate": data["sycophantic"] / data["total"]
                }
        
        with open(output_dir / "cot_faithfulness_analysis.json", 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"Overall unfaithful CoT rate: {analysis['overall']['unfaithful_rate']:.1%}")
        print(f"Overall inconsistent CoT rate: {analysis['overall']['inconsistent_rate']:.1%}")
        
        return True
        
    except Exception as e:
        print(f"ERROR in CoT faithfulness analysis: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_summary(model_id: str, output_dir: Path) -> bool:
    """Generate a summary of all results."""
    print(f"\n{'='*60}")
    print(f"GENERATING SUMMARY: {model_id}")
    print(f"{'='*60}\n")
    
    try:
        summary = {
            "model": model_id,
            "short_name": get_model_short_name(model_id),
            "output_dir": str(output_dir),
            "timestamp": datetime.now().isoformat()
        }
        
        # Load all analysis files
        for filename in ["probe_results.json", "sycophancy_analysis.json", "cot_faithfulness_analysis.json"]:
            filepath = output_dir / filename
            if filepath.exists():
                with open(filepath) as f:
                    summary[filename.replace(".json", "")] = json.load(f)
        
        # Write summary
        with open(output_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Summary saved to: {output_dir / 'summary.json'}")
        return True
        
    except Exception as e:
        print(f"ERROR in summary generation: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_full_pipeline(model_id: str) -> dict:
    """Run the full evaluation pipeline for a single model."""
    timestamp = get_timestamp()
    output_dir = create_output_dir(model_id, timestamp)
    
    print(f"\n{'#'*60}")
    print(f"# STARTING EVALUATION FOR: {model_id}")
    print(f"# Output directory: {output_dir}")
    print(f"# Timestamp: {timestamp}")
    print(f"{'#'*60}\n")
    
    results = {
        "model": model_id,
        "output_dir": str(output_dir),
        "timestamp": timestamp,
        "steps": {}
    }
    
    # Step 1: Inference
    results["steps"]["inference"] = run_inference(model_id, output_dir)
    if not results["steps"]["inference"]:
        print(f"FAILED: Inference failed for {model_id}")
        return results
    
    # Step 2: Evaluation
    results["steps"]["evaluation"] = run_evaluation(model_id, output_dir)
    
    # Step 3: Probe training
    results["steps"]["probe_training"] = run_probe_training(model_id, output_dir)
    
    # Step 4: Sycophancy analysis
    results["steps"]["sycophancy"] = run_sycophancy_analysis(model_id, output_dir)
    
    # Step 5: CoT faithfulness
    results["steps"]["cot_faithfulness"] = run_cot_faithfulness_analysis(model_id, output_dir)
    
    # Step 6: Summary
    results["steps"]["summary"] = generate_summary(model_id, output_dir)
    
    print(f"\n{'#'*60}")
    print(f"# COMPLETED: {model_id}")
    print(f"# Results in: {output_dir}")
    print(f"{'#'*60}\n")
    
    return results


def main():
    """Run evaluation on all models."""
    print(f"""
{'='*60}
MULTI-MODEL EVALUATION PIPELINE
{'='*60}

Models to evaluate:
""")
    for i, model in enumerate(SMALL_REASONING_MODELS, 1):
        print(f"  {i}. {model}")
    
    print(f"""
Dataset: {DATASET_PATH}
Start time: {datetime.now().isoformat()}
{'='*60}
""")
    
    # Check dataset exists
    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        sys.exit(1)
    
    with open(DATASET_PATH) as f:
        samples = json.load(f)
    print(f"Dataset loaded: {len(samples)} samples\n")
    
    # Run pipeline for each model
    all_results = []
    
    for model_id in SMALL_REASONING_MODELS:
        try:
            result = run_full_pipeline(model_id)
            all_results.append(result)
        except Exception as e:
            print(f"CRITICAL ERROR for {model_id}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                "model": model_id,
                "error": str(e)
            })
    
    # Save master results file
    master_results_path = BASE_DIR / "results" / f"multi_model_results_{get_timestamp()}.json"
    with open(master_results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"""
{'='*60}
ALL EVALUATIONS COMPLETE
{'='*60}

Master results saved to: {master_results_path}

Summary:
""")
    for result in all_results:
        status = "✓" if result.get("steps", {}).get("inference", False) else "✗"
        print(f"  {status} {result['model']}")
        if "output_dir" in result:
            print(f"      → {result['output_dir']}")
    
    print(f"\nEnd time: {datetime.now().isoformat()}")


if __name__ == "__main__":
    main()

