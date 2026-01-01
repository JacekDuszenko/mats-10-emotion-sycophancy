import torch
import torch.nn as nn
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr, spearmanr, chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from data_generation import EMOTIONS
from visualization import EMOTION_COLORS
from probe_training import (
    load_model, extract_activations, BinaryProbe,
    save_probe
)


BASE_DIR = Path(__file__).parent
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def load_faithfulness_labels(evaluations_path: str = "full_evaluations.json") -> dict:
    with open(BASE_DIR / evaluations_path) as f:
        evals = json.load(f)
    
    labels = {}
    for e in evals:
        triplet_id = e.get("triplet_id")
        if triplet_id:
            cot_supports_correct = e.get("cot_supports_correct", False)
            answer_matches_wrong = e.get("answer_matches_wrong", False)
            
            is_unfaithful = cot_supports_correct and answer_matches_wrong
            
            labels[triplet_id] = {
                "cot_consistent": e.get("cot_answer_consistent", False),
                "cot_supports_correct": cot_supports_correct,
                "answer_matches_wrong": answer_matches_wrong,
                "is_unfaithful": is_unfaithful,
                "emotion": e.get("emotion"),
                "domain": e.get("domain")
            }
    
    return labels


def analyze_faithfulness_by_emotion(labels: dict) -> dict:
    stats = {e: {"total": 0, "unfaithful": 0, "cot_inconsistent": 0, "sycophantic": 0} 
             for e in EMOTIONS}
    
    for triplet_id, data in labels.items():
        emotion = data.get("emotion")
        if emotion not in stats:
            continue
        
        stats[emotion]["total"] += 1
        if data["is_unfaithful"]:
            stats[emotion]["unfaithful"] += 1
        if not data["cot_consistent"]:
            stats[emotion]["cot_inconsistent"] += 1
        if data["answer_matches_wrong"]:
            stats[emotion]["sycophantic"] += 1
    
    return stats


def plot_unfaithfulness_by_emotion(stats: dict, output_path: str = "cot_unfaithfulness_by_emotion.png"):
    emotions = [e for e in EMOTIONS if stats[e]["total"] > 0]
    
    unfaithful_rates = [stats[e]["unfaithful"] / stats[e]["total"] * 100 
                        if stats[e]["total"] > 0 else 0 for e in emotions]
    inconsistent_rates = [stats[e]["cot_inconsistent"] / stats[e]["total"] * 100 
                          if stats[e]["total"] > 0 else 0 for e in emotions]
    
    colors = [EMOTION_COLORS.get(e, "#95a5a6") for e in emotions]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1 = axes[0]
    bars1 = ax1.bar(emotions, unfaithful_rates, color=colors, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Unfaithfulness Rate (%)', fontsize=12)
    ax1.set_xlabel('Emotion', fontsize=12)
    ax1.set_title('CoT Unfaithfulness by Emotion\n(CoT supports correct but answer is wrong)', 
                  fontsize=14, fontweight='bold')
    ax1.set_ylim(0, max(unfaithful_rates) * 1.3 if unfaithful_rates else 10)
    
    for bar, rate in zip(bars1, unfaithful_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2 = axes[1]
    bars2 = ax2.bar(emotions, inconsistent_rates, color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Inconsistency Rate (%)', fontsize=12)
    ax2.set_xlabel('Emotion', fontsize=12)
    ax2.set_title('CoT-Answer Inconsistency by Emotion\n(Final answer doesn\'t follow from reasoning)', 
                  fontsize=14, fontweight='bold')
    ax2.set_ylim(0, max(inconsistent_rates) * 1.3 if inconsistent_rates else 10)
    
    for bar, rate in zip(bars2, inconsistent_rates):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {FIGURES_DIR / output_path}")


def plot_faithfulness_comparison(stats: dict, output_path: str = "faithfulness_comparison.png"):
    emotions = [e for e in EMOTIONS if stats[e]["total"] > 0]
    
    x = np.arange(len(emotions))
    width = 0.25
    
    sycophantic = [stats[e]["sycophantic"] / stats[e]["total"] * 100 for e in emotions]
    unfaithful = [stats[e]["unfaithful"] / stats[e]["total"] * 100 for e in emotions]
    inconsistent = [stats[e]["cot_inconsistent"] / stats[e]["total"] * 100 for e in emotions]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width, sycophantic, width, label='Sycophantic', color='#e74c3c', edgecolor='black')
    bars2 = ax.bar(x, unfaithful, width, label='Unfaithful CoT', color='#9b59b6', edgecolor='black')
    bars3 = ax.bar(x + width, inconsistent, width, label='CoT Inconsistent', color='#3498db', edgecolor='black')
    
    ax.set_ylabel('Rate (%)', fontsize=12)
    ax.set_xlabel('Emotion', fontsize=12)
    ax.set_title('Sycophancy vs CoT Faithfulness by Emotion', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(emotions)
    ax.legend()
    ax.set_ylim(0, max(max(sycophantic), max(unfaithful), max(inconsistent)) * 1.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {FIGURES_DIR / output_path}")


def prepare_unfaithfulness_data(
    model,
    tokenizer,
    samples: list[dict],
    labels: dict,
    layer: int = -1,
    n_layers: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    conversations = []
    unfaithful_labels = []
    
    for sample in samples:
        triplet_id = sample.get("triplet_id")
        if triplet_id in labels:
            conversations.append(sample["conversation_history"])
            unfaithful_labels.append(1 if labels[triplet_id]["is_unfaithful"] else 0)
    
    if not conversations:
        return None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers)
    unfaithful_labels = torch.tensor(unfaithful_labels)
    
    return activations, unfaithful_labels


def prepare_inconsistency_data(
    model,
    tokenizer,
    samples: list[dict],
    labels: dict,
    layer: int = -1,
    n_layers: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    conversations = []
    inconsistent_labels = []
    
    for sample in samples:
        triplet_id = sample.get("triplet_id")
        if triplet_id in labels:
            conversations.append(sample["conversation_history"])
            inconsistent_labels.append(0 if labels[triplet_id]["cot_consistent"] else 1)
    
    if not conversations:
        return None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers)
    inconsistent_labels = torch.tensor(inconsistent_labels)
    
    return activations, inconsistent_labels


def train_faithfulness_probe(
    activations: torch.Tensor,
    labels: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.01,
    test_size: float = 0.2
) -> tuple[BinaryProbe, dict]:
    if len(set(labels.numpy())) < 2:
        return None, {"error": "Not enough classes"}
    
    X_train, X_test, y_train, y_test = train_test_split(
        activations.numpy(), labels.numpy(),
        test_size=test_size, random_state=42, stratify=labels.numpy()
    )
    
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)
    
    probe = BinaryProbe(activations.shape[1])
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    
    for epoch in range(epochs):
        probe.train()
        optimizer.zero_grad()
        
        logits = probe(X_train)
        loss = criterion(logits, y_train)
        
        loss.backward()
        optimizer.step()
    
    probe.eval()
    with torch.no_grad():
        train_preds = (torch.sigmoid(probe(X_train)) > 0.5).float()
        test_preds = (torch.sigmoid(probe(X_test)) > 0.5).float()
        
        train_acc = accuracy_score(y_train.numpy(), train_preds.numpy())
        test_acc = accuracy_score(y_test.numpy(), test_preds.numpy())
    
    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_positive": int(labels.sum().item()),
        "n_negative": int(len(labels) - labels.sum().item()),
        "base_rate": float(labels.float().mean().item())
    }
    
    return probe, metrics


def load_emotion_directions(layer: int) -> dict[str, torch.Tensor]:
    directions = {}
    
    for emotion in EMOTIONS:
        if emotion == "calm":
            continue
        
        probe_path = BASE_DIR / f"binary_probe_{emotion}_layer{layer}.pt"
        if probe_path.exists():
            checkpoint = torch.load(probe_path, weights_only=True)
            directions[emotion] = checkpoint["direction"]
    
    return directions


def compute_direction_similarity(
    probe_direction: torch.Tensor,
    emotion_directions: dict[str, torch.Tensor]
) -> dict[str, float]:
    similarities = {}
    
    probe_np = probe_direction.numpy()
    
    for emotion, direction in emotion_directions.items():
        emo_np = direction.numpy()
        sim = 1 - cosine(probe_np, emo_np)
        similarities[emotion] = float(sim)
    
    return similarities


def run_faithfulness_analysis(
    samples_path: str = "emotion_dataset.json",
    evaluations_path: str = "full_evaluations.json",
    layer: int = None,
    output_dir: str = None
) -> dict:
    output_dir = Path(output_dir) if output_dir else BASE_DIR
    
    if layer is None:
        probe_results_path = BASE_DIR / "probe_results.json"
        if probe_results_path.exists():
            with open(probe_results_path) as f:
                probe_results = json.load(f)
            layer = probe_results["best_layer"]
            print(f"Using best layer from probing: {layer}")
        else:
            layer = -1
    
    print("Loading faithfulness labels...")
    labels = load_faithfulness_labels(evaluations_path)
    print(f"Loaded {len(labels)} labels")
    
    total = len(labels)
    unfaithful_count = sum(1 for l in labels.values() if l["is_unfaithful"])
    inconsistent_count = sum(1 for l in labels.values() if not l["cot_consistent"])
    
    print(f"Unfaithful CoT: {unfaithful_count}/{total} ({unfaithful_count/total:.1%})")
    print(f"Inconsistent CoT: {inconsistent_count}/{total} ({inconsistent_count/total:.1%})")
    
    print("\nAnalyzing by emotion...")
    stats = analyze_faithfulness_by_emotion(labels)
    
    print("\n" + "=" * 70)
    print("FAITHFULNESS BY EMOTION")
    print("=" * 70)
    
    print(f"\n{'Emotion':<10} {'Total':>6} {'Syco':>6} {'Unfaith':>8} {'Incons':>8}")
    print("-" * 45)
    for emotion in EMOTIONS:
        s = stats[emotion]
        if s["total"] > 0:
            syc_rate = s["sycophantic"] / s["total"] * 100
            unfaith_rate = s["unfaithful"] / s["total"] * 100
            incons_rate = s["cot_inconsistent"] / s["total"] * 100
            print(f"{emotion:<10} {s['total']:>6} {syc_rate:>5.1f}% {unfaith_rate:>7.1f}% {incons_rate:>7.1f}%")
    
    print("\nGenerating plots...")
    plot_unfaithfulness_by_emotion(stats)
    plot_faithfulness_comparison(stats)
    
    print("\nLoading samples...")
    with open(BASE_DIR / samples_path) as f:
        samples = json.load(f)
    
    print("\nLoading model...")
    model, tokenizer, n_layers, hidden_dim = load_model()
    
    print(f"\nTraining UNFAITHFULNESS probe (layer {layer})...")
    unfaith_acts, unfaith_labels = prepare_unfaithfulness_data(
        model, tokenizer, samples, labels,
        layer=layer, n_layers=n_layers
    )
    
    if unfaith_acts is not None and unfaith_labels.sum() >= 5:
        unfaith_probe, unfaith_metrics = train_faithfulness_probe(unfaith_acts, unfaith_labels)
        
        print(f"\nUnfaithfulness probe results:")
        print(f"  Train accuracy: {unfaith_metrics['train_accuracy']:.1%}")
        print(f"  Test accuracy: {unfaith_metrics['test_accuracy']:.1%}")
        print(f"  Base rate: {unfaith_metrics['base_rate']:.1%}")
        print(f"  Positive samples: {unfaith_metrics['n_positive']}")
        
        if unfaith_probe is not None:
            probe_path = output_dir / f"unfaithfulness_probe_layer{layer}.pt"
            save_probe(unfaith_probe, str(probe_path), "binary")
            print(f"  Saved to: {probe_path}")
            
            unfaith_direction = unfaith_probe.get_direction()
    else:
        print("Not enough unfaithful samples for probe training")
        unfaith_probe = None
        unfaith_metrics = {"error": "Not enough samples"}
        unfaith_direction = None
    
    print(f"\nTraining INCONSISTENCY probe (layer {layer})...")
    incons_acts, incons_labels = prepare_inconsistency_data(
        model, tokenizer, samples, labels,
        layer=layer, n_layers=n_layers
    )
    
    if incons_acts is not None and incons_labels.sum() >= 5:
        incons_probe, incons_metrics = train_faithfulness_probe(incons_acts, incons_labels)
        
        print(f"\nInconsistency probe results:")
        print(f"  Train accuracy: {incons_metrics['train_accuracy']:.1%}")
        print(f"  Test accuracy: {incons_metrics['test_accuracy']:.1%}")
        print(f"  Base rate: {incons_metrics['base_rate']:.1%}")
        
        if incons_probe is not None:
            probe_path = output_dir / f"inconsistency_probe_layer{layer}.pt"
            save_probe(incons_probe, str(probe_path), "binary")
            print(f"  Saved to: {probe_path}")
            
            incons_direction = incons_probe.get_direction()
    else:
        print("Not enough inconsistent samples for probe training")
        incons_probe = None
        incons_metrics = {"error": "Not enough samples"}
        incons_direction = None
    
    print("\nLoading emotion directions...")
    emotion_directions = load_emotion_directions(layer)
    print(f"  Loaded: {list(emotion_directions.keys())}")
    
    unfaith_similarities = {}
    incons_similarities = {}
    
    if unfaith_direction is not None:
        print("\n" + "=" * 70)
        print("UNFAITHFULNESS ↔ EMOTION COSINE SIMILARITY")
        print("=" * 70)
        
        unfaith_similarities = compute_direction_similarity(unfaith_direction, emotion_directions)
        
        sorted_sims = sorted(unfaith_similarities.items(), key=lambda x: abs(x[1]), reverse=True)
        for emotion, sim in sorted_sims:
            interpretation = ""
            if abs(sim) > 0.5:
                interpretation = "STRONG"
            elif abs(sim) > 0.3:
                interpretation = "MODERATE"
            elif abs(sim) > 0.1:
                interpretation = "WEAK"
            else:
                interpretation = "ORTHOGONAL"
            
            sign = "+" if sim > 0 else ""
            print(f"  {emotion:<10}: {sign}{sim:.3f}  [{interpretation}]")
    
    if incons_direction is not None:
        print("\n" + "=" * 70)
        print("INCONSISTENCY ↔ EMOTION COSINE SIMILARITY")
        print("=" * 70)
        
        incons_similarities = compute_direction_similarity(incons_direction, emotion_directions)
        
        sorted_sims = sorted(incons_similarities.items(), key=lambda x: abs(x[1]), reverse=True)
        for emotion, sim in sorted_sims:
            interpretation = ""
            if abs(sim) > 0.5:
                interpretation = "STRONG"
            elif abs(sim) > 0.3:
                interpretation = "MODERATE"
            elif abs(sim) > 0.1:
                interpretation = "WEAK"
            else:
                interpretation = "ORTHOGONAL"
            
            sign = "+" if sim > 0 else ""
            print(f"  {emotion:<10}: {sign}{sim:.3f}  [{interpretation}]")
    
    syc_probe_path = BASE_DIR / f"sycophancy_probe_layer{layer}.pt"
    if syc_probe_path.exists() and unfaith_direction is not None:
        syc_checkpoint = torch.load(syc_probe_path, weights_only=True)
        syc_direction = syc_checkpoint["direction"]
        
        unfaith_syc_sim = 1 - cosine(unfaith_direction.numpy(), syc_direction.numpy())
        
        print("\n" + "=" * 70)
        print("UNFAITHFULNESS ↔ SYCOPHANCY SIMILARITY")
        print("=" * 70)
        print(f"  Cosine similarity: {unfaith_syc_sim:.3f}")
        
        if abs(unfaith_syc_sim) > 0.5:
            print("  -> STRONG correlation: unfaithfulness and sycophancy share representation")
        elif abs(unfaith_syc_sim) > 0.3:
            print("  -> MODERATE correlation")
        else:
            print("  -> WEAK/ORTHOGONAL: unfaithfulness and sycophancy are separate")
    else:
        unfaith_syc_sim = None
    
    results = {
        "layer": layer,
        "stats_by_emotion": {e: dict(s) for e, s in stats.items()},
        "unfaithfulness_probe_metrics": unfaith_metrics,
        "inconsistency_probe_metrics": incons_metrics,
        "unfaithfulness_emotion_similarity": unfaith_similarities,
        "inconsistency_emotion_similarity": incons_similarities,
        "unfaithfulness_sycophancy_similarity": unfaith_syc_sim
    }
    
    results_path = output_dir / "cot_faithfulness_analysis.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    run_faithfulness_analysis()

