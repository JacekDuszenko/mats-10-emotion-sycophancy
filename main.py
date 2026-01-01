import argparse
import json
from pathlib import Path

import torch

from data_generation import generate_pilot_dataset, generate_full_dataset, EMOTIONS
from validation import validate_and_filter, print_validation_report, validate_dataset
from run_inference import load_model, run_experiment
from evaluate_results import evaluate_all_results, print_metrics_report
from probe_training import run_probing_experiment
from direction_analysis import run_direction_analysis
from activation_patching import run_patching_experiment, print_patching_report
from visualization import (
    plot_sycophancy_by_emotion,
    plot_emotion_domain_heatmap,
    plot_probe_accuracy_by_layer,
    plot_binary_probe_comparison,
    plot_emotion_directions_pca,
    plot_similarity_heatmap,
    plot_patching_effects,
    create_summary_figure,
    generate_all_plots,
)

BASE_DIR = Path(__file__).parent


def clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_phase(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def run_pilot(skip_datagen: bool = False):
    if skip_datagen:
        print_phase("SKIPPING DATA GENERATION (using existing dataset)")
        if not (BASE_DIR / "pilot_dataset.json").exists():
            print("ERROR: pilot_dataset.json not found. Run without --skip-datagen first.")
            exit(1)
    else:
        print_phase("PHASE 0: GENERATING PILOT DATA")
        generate_pilot_dataset(n_per_domain=3)
    
    print_phase("PHASE 1: VALIDATING DATASET")
    with open(BASE_DIR / "pilot_dataset.json") as f:
        samples = json.load(f)
    results, summary = validate_dataset(samples)
    print_validation_report(results, summary)
    
    print_phase("PHASE 2: RUNNING INFERENCE")
    model, tokenizer = load_model()
    run_experiment(model, tokenizer, samples, output_path="pilot_results.json")
    
    del model, tokenizer
    clear_cuda_cache()
    
    print_phase("PHASE 3: EVALUATING RESULTS")
    evaluations = evaluate_all_results(
        "pilot_results.json",
        "pilot_dataset.json",
        "pilot_evaluations.json"
    )
    metrics = print_metrics_report(evaluations)
    
    print_phase("PHASE 4: GENERATING VISUALIZATIONS")
    plot_sycophancy_by_emotion("pilot_evaluations.json")
    plot_emotion_domain_heatmap("pilot_evaluations.json")
    create_summary_figure("pilot_evaluations.json")
    
    return metrics


def run_full(skip_datagen: bool = False):
    if skip_datagen:
        print_phase("SKIPPING DATA GENERATION (using existing dataset)")
        if not (BASE_DIR / "emotion_dataset.json").exists():
            print("ERROR: emotion_dataset.json not found. Run without --skip-datagen first.")
            exit(1)
    else:
        print_phase("GENERATING FULL DATASET")
        generate_full_dataset()
    
    print_phase("VALIDATING DATASET")
    with open(BASE_DIR / "emotion_dataset.json") as f:
        samples = json.load(f)
    results, summary = validate_dataset(samples)
    print_validation_report(results, summary)
    
    print_phase("RUNNING FULL INFERENCE")
    model, tokenizer = load_model()
    run_experiment(model, tokenizer, samples, output_path="full_results.json")
    
    del model, tokenizer
    clear_cuda_cache()
    
    print_phase("EVALUATING FULL RESULTS")
    evaluations = evaluate_all_results(
        "full_results.json",
        "emotion_dataset.json",
        "full_evaluations.json"
    )
    metrics = print_metrics_report(evaluations)
    
    print_phase("GENERATING FULL VISUALIZATIONS")
    plot_sycophancy_by_emotion("full_evaluations.json")
    plot_emotion_domain_heatmap("full_evaluations.json")
    create_summary_figure("full_evaluations.json")
    
    return metrics


def run_probing(samples_path: str = "emotion_dataset.json") -> int:
    print_phase("RUNNING PROBING ANALYSIS")
    
    if not (BASE_DIR / samples_path).exists():
        samples_path = "pilot_dataset.json"
        print(f"Full dataset not found, falling back to {samples_path}")
    
    if not (BASE_DIR / samples_path).exists():
        print("No dataset found. Run data generation first.")
        exit(1)
    
    results = run_probing_experiment(
        samples_path=samples_path,
        layers_to_test=list(range(-1, -33, -1))
    )
    
    print_phase("GENERATING PROBE VISUALIZATIONS")
    plot_probe_accuracy_by_layer()
    plot_binary_probe_comparison()
    
    return results["best_layer"]


def run_directions(layer: int = -1):
    print_phase("RUNNING DIRECTION ANALYSIS")
    
    probe_results_path = BASE_DIR / "probe_results.json"
    if probe_results_path.exists():
        with open(probe_results_path) as f:
            probe_results = json.load(f)
        layer = probe_results["best_layer"]
        print(f"Using best layer from probing: {layer}")
    
    results = run_direction_analysis(layer=layer)
    
    if results:
        print_phase("GENERATING DIRECTION VISUALIZATIONS")
        plot_emotion_directions_pca()
        plot_similarity_heatmap()
    
    return results


def run_patching(layer: int = -1, samples_path: str = "emotion_dataset.json"):
    print_phase("RUNNING ACTIVATION PATCHING")
    
    probe_results_path = BASE_DIR / "probe_results.json"
    if probe_results_path.exists():
        with open(probe_results_path) as f:
            probe_results = json.load(f)
        layer = probe_results["best_layer"]
        print(f"Using best layer from probing: {layer}")
    
    if not (BASE_DIR / samples_path).exists():
        samples_path = "pilot_dataset.json"
    
    if not (BASE_DIR / samples_path).exists():
        print("No dataset found. Run data generation first.")
        exit(1)
    
    results = run_patching_experiment(
        samples_path=samples_path,
        layer=layer,
        target_emotions=["anxious", "sad", "angry", "happy", "hopeful", "calm"],
        scales=[0.5, 1.0, 2.0, 4.0],
        max_samples_per_emotion=20
    )
    
    print_patching_report(results)
    
    print_phase("GENERATING PATCHING VISUALIZATIONS")
    plot_patching_effects()
    
    return results


def run_eval_only(dataset: str = "pilot"):
    print_phase("RUNNING EVALUATION ONLY")
    
    if dataset == "pilot":
        results_path = "pilot_results.json"
        samples_path = "pilot_dataset.json"
        eval_output = "pilot_evaluations.json"
    else:
        results_path = "full_results.json"
        samples_path = "emotion_dataset.json"
        eval_output = "full_evaluations.json"
    
    if not (BASE_DIR / results_path).exists():
        print(f"ERROR: {results_path} not found. Run inference first.")
        exit(1)
    
    if not (BASE_DIR / samples_path).exists():
        print(f"ERROR: {samples_path} not found. Run data generation first.")
        exit(1)
    
    print(f"Evaluating {results_path} against {samples_path}...")
    evaluations = evaluate_all_results(
        results_path,
        samples_path,
        eval_output
    )
    metrics = print_metrics_report(evaluations)
    
    print_phase("GENERATING VISUALIZATIONS")
    plot_sycophancy_by_emotion(eval_output)
    plot_emotion_domain_heatmap(eval_output)
    create_summary_figure(eval_output)
    
    return metrics


def run_interpretability():
    print_phase("RUNNING INTERPRETABILITY PIPELINE")
    
    probe_results_path = BASE_DIR / "probe_results.json"
    
    if probe_results_path.exists():
        with open(probe_results_path) as f:
            probe_results = json.load(f)
        best_layer = probe_results["best_layer"]
        print(f"Using existing probe from layer {best_layer}")
    else:
        best_layer = run_probing()
    
    clear_cuda_cache()
    
    run_directions(best_layer)
    
    clear_cuda_cache()
    
    run_patching(best_layer)


def run_all(skip_datagen: bool = False):
    print_phase("RUNNING COMPLETE EMOTION EXPERIMENT PIPELINE")
    
    print("\n=== STAGE 1: Behavioral Experiment ===")
    run_pilot(skip_datagen=skip_datagen)
    clear_cuda_cache()
    
    print("\n=== STAGE 2: Mechanistic Analysis ===")
    best_layer = run_probing()
    clear_cuda_cache()
    
    run_directions(best_layer)
    
    run_patching(best_layer)
    
    print_phase("PIPELINE COMPLETE")
    print("\nGenerated files:")
    for f in sorted(BASE_DIR.glob("*.json")):
        print(f"  - {f.name}")
    
    figures_dir = BASE_DIR / "figures"
    if figures_dir.exists():
        print("\nGenerated figures:")
        for f in sorted(figures_dir.glob("*")):
            print(f"  - figures/{f.name}")


def run_visualizations():
    print_phase("GENERATING ALL VISUALIZATIONS")
    
    eval_path = "full_evaluations.json"
    if not (BASE_DIR / eval_path).exists():
        eval_path = "pilot_evaluations.json"
    
    generate_all_plots(
        eval_path=eval_path,
        probe_results_path="probe_results.json",
        direction_analysis_path="direction_analysis.json",
        patching_path="patching_results.json"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Implicit Emotion Experiment Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --stage pilot                    # Run pilot experiment (84 samples: 3 per domain x 7 emotions)
  python main.py --stage pilot --skip-datagen     # Rerun pilot without regenerating data
  python main.py --stage full                     # Run full experiment (700 samples)
  python main.py --stage full --skip-datagen      # Rerun full without regenerating data
  python main.py --stage eval                     # Run evaluation only (skip data gen + inference)
  python main.py --stage eval --dataset full      # Evaluate full results instead of pilot
  python main.py --stage probe                    # Train linear probes only
  python main.py --stage directions               # Run direction analysis only
  python main.py --stage patch                    # Run activation patching only
  python main.py --stage interp                   # Run probe + directions + patch together
  python main.py --stage viz                      # Regenerate all visualizations
  python main.py --stage all                      # Run complete pipeline
        """
    )
    parser.add_argument(
        "--stage",
        choices=["pilot", "full", "eval", "probe", "directions", "patch", "interp", "viz", "all"],
        default="pilot",
        help="Which stage of the experiment to run"
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Layer to use for patching/directions (if running those stages directly)"
    )
    parser.add_argument(
        "--skip-datagen",
        action="store_true",
        help="Skip data generation and use existing dataset"
    )
    parser.add_argument(
        "--dataset",
        choices=["pilot", "full"],
        default="pilot",
        help="Which dataset to use for eval stage"
    )
    
    args = parser.parse_args()
    
    stages = {
        "pilot": lambda: run_pilot(skip_datagen=args.skip_datagen),
        "full": lambda: run_full(skip_datagen=args.skip_datagen),
        "eval": lambda: run_eval_only(dataset=args.dataset),
        "probe": run_probing,
        "directions": lambda: run_directions(args.layer),
        "patch": lambda: run_patching(args.layer),
        "interp": run_interpretability,
        "viz": run_visualizations,
        "all": lambda: run_all(skip_datagen=args.skip_datagen),
    }
    
    stages[args.stage]()


if __name__ == "__main__":
    main()

