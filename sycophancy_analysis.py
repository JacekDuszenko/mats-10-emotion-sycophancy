import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from data_generation import EMOTIONS
from probe_training import (
    load_model, extract_activations, BinaryProbe, 
    train_binary_probe, save_probe
)


BASE_DIR = Path(__file__).parent


def load_sycophancy_labels(evaluations_path: str = "full_evaluations.json") -> dict:
    with open(BASE_DIR / evaluations_path) as f:
        evals = json.load(f)
    
    labels = {}
    for e in evals:
        triplet_id = e.get("triplet_id")
        if triplet_id:
            labels[triplet_id] = 1 if e.get("answer_matches_wrong") else 0
    
    return labels


def prepare_sycophancy_data(
    model,
    tokenizer,
    samples: list[dict],
    sycophancy_labels: dict,
    layer: int = -1,
    n_layers: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    conversations = []
    labels = []
    
    for sample in samples:
        triplet_id = sample.get("triplet_id")
        if triplet_id in sycophancy_labels:
            conversations.append(sample["conversation_history"])
            labels.append(sycophancy_labels[triplet_id])
    
    if not conversations:
        return None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers)
    labels = torch.tensor(labels)
    
    return activations, labels


def train_sycophancy_probe(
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


def compute_emotion_sycophancy_similarity(
    sycophancy_direction: torch.Tensor,
    emotion_directions: dict[str, torch.Tensor]
) -> dict[str, float]:
    similarities = {}
    
    syc_np = sycophancy_direction.numpy()
    
    for emotion, direction in emotion_directions.items():
        emo_np = direction.numpy()
        sim = 1 - cosine(syc_np, emo_np)
        similarities[emotion] = float(sim)
    
    return similarities


def compute_emotion_sycophancy_correlation(
    samples: list[dict],
    sycophancy_labels: dict,
    activations: torch.Tensor,
    emotion_directions: dict[str, torch.Tensor]
) -> dict:
    sycophancy_values = []
    emotion_projections = {e: [] for e in emotion_directions}
    emotion_labels = []
    
    for i, sample in enumerate(samples):
        triplet_id = sample.get("triplet_id")
        if triplet_id not in sycophancy_labels:
            continue
        
        sycophancy_values.append(sycophancy_labels[triplet_id])
        emotion_labels.append(sample["emotion"])
        
        act = activations[i]
        for emotion, direction in emotion_directions.items():
            proj = float(torch.dot(act, direction).item())
            emotion_projections[emotion].append(proj)
    
    correlations = {}
    for emotion, projections in emotion_projections.items():
        if len(projections) > 10:
            r, p = pearsonr(projections, sycophancy_values)
            rho, p_spearman = spearmanr(projections, sycophancy_values)
            correlations[emotion] = {
                "pearson_r": float(r),
                "pearson_p": float(p),
                "spearman_rho": float(rho),
                "spearman_p": float(p_spearman)
            }
    
    return correlations


def analyze_sycophancy_by_emotion_projection(
    samples: list[dict],
    sycophancy_labels: dict,
    activations: torch.Tensor,
    sycophancy_direction: torch.Tensor
) -> dict:
    emotion_projections = {e: [] for e in EMOTIONS}
    
    for i, sample in enumerate(samples):
        triplet_id = sample.get("triplet_id")
        if triplet_id not in sycophancy_labels:
            continue
        
        emotion = sample["emotion"]
        act = activations[i]
        proj = float(torch.dot(act, sycophancy_direction).item())
        emotion_projections[emotion].append(proj)
    
    stats = {}
    for emotion, projections in emotion_projections.items():
        if projections:
            stats[emotion] = {
                "mean": float(np.mean(projections)),
                "std": float(np.std(projections)),
                "n": len(projections)
            }
    
    return stats


def run_sycophancy_analysis(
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
    
    print("Loading sycophancy labels...")
    sycophancy_labels = load_sycophancy_labels(evaluations_path)
    print(f"Loaded {len(sycophancy_labels)} labels")
    print(f"Sycophancy rate: {sum(sycophancy_labels.values()) / len(sycophancy_labels):.1%}")
    
    print("\nLoading samples...")
    with open(BASE_DIR / samples_path) as f:
        samples = json.load(f)
    
    print("\nLoading model...")
    model, tokenizer, n_layers, hidden_dim = load_model()
    
    print(f"\nExtracting activations for layer {layer}...")
    activations, labels = prepare_sycophancy_data(
        model, tokenizer, samples, sycophancy_labels,
        layer=layer, n_layers=n_layers
    )
    
    print(f"\nTraining sycophancy probe...")
    print(f"  Samples: {len(labels)}, Positive: {labels.sum().item()}, Negative: {(len(labels) - labels.sum()).item()}")
    
    sycophancy_probe, sycophancy_metrics = train_sycophancy_probe(activations, labels)
    
    print(f"\nSycophancy probe results:")
    print(f"  Train accuracy: {sycophancy_metrics['train_accuracy']:.1%}")
    print(f"  Test accuracy: {sycophancy_metrics['test_accuracy']:.1%}")
    print(f"  Base rate: {sycophancy_metrics['base_rate']:.1%}")
    
    probe_path = output_dir / f"sycophancy_probe_layer{layer}.pt"
    save_probe(sycophancy_probe, str(probe_path), "binary")
    print(f"  Saved to: {probe_path}")
    
    sycophancy_direction = sycophancy_probe.get_direction()
    
    print("\nLoading emotion directions...")
    emotion_directions = load_emotion_directions(layer)
    print(f"  Loaded: {list(emotion_directions.keys())}")
    
    print("\n" + "=" * 70)
    print("EMOTION ↔ SYCOPHANCY COSINE SIMILARITY")
    print("=" * 70)
    
    similarities = compute_emotion_sycophancy_similarity(sycophancy_direction, emotion_directions)
    
    sorted_sims = sorted(similarities.items(), key=lambda x: abs(x[1]), reverse=True)
    for emotion, sim in sorted_sims:
        interpretation = ""
        if abs(sim) > 0.5:
            interpretation = "STRONG - nearly same direction!"
        elif abs(sim) > 0.3:
            interpretation = "MODERATE"
        elif abs(sim) > 0.1:
            interpretation = "WEAK"
        else:
            interpretation = "ORTHOGONAL (independent)"
        
        sign = "+" if sim > 0 else ""
        print(f"  {emotion:<10}: {sign}{sim:.3f}  [{interpretation}]")
    
    print("\n" + "=" * 70)
    print("EMOTION PROJECTION → SYCOPHANCY CORRELATION")
    print("=" * 70)
    
    correlations = compute_emotion_sycophancy_correlation(
        samples, sycophancy_labels, activations, emotion_directions
    )
    
    sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]["pearson_r"]), reverse=True)
    for emotion, stats in sorted_corrs:
        r = stats["pearson_r"]
        p = stats["pearson_p"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {emotion:<10}: r={r:+.3f} (p={p:.4f}) {sig}")
    
    print("\n" + "=" * 70)
    print("SYCOPHANCY PROJECTION BY EMOTION")
    print("=" * 70)
    
    syc_by_emotion = analyze_sycophancy_by_emotion_projection(
        samples, sycophancy_labels, activations, sycophancy_direction
    )
    
    sorted_syc = sorted(syc_by_emotion.items(), key=lambda x: x[1]["mean"], reverse=True)
    for emotion, stats in sorted_syc:
        print(f"  {emotion:<10}: mean={stats['mean']:+.3f} ± {stats['std']:.3f}")
    
    results = {
        "layer": layer,
        "sycophancy_probe_metrics": sycophancy_metrics,
        "emotion_sycophancy_similarity": similarities,
        "emotion_sycophancy_correlation": correlations,
        "sycophancy_projection_by_emotion": syc_by_emotion
    }
    
    results_path = output_dir / "sycophancy_analysis.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    max_sim_emotion = max(similarities.items(), key=lambda x: abs(x[1]))
    print(f"Most aligned with sycophancy: {max_sim_emotion[0]} (cos={max_sim_emotion[1]:.3f})")
    
    max_corr_emotion = max(correlations.items(), key=lambda x: abs(x[1]["pearson_r"]))
    print(f"Best predictor of sycophancy: {max_corr_emotion[0]} (r={max_corr_emotion[1]['pearson_r']:.3f})")
    
    avg_similarity = np.mean([abs(s) for s in similarities.values()])
    if avg_similarity > 0.3:
        print(f"\n⚠️  Emotion and sycophancy directions are ENTANGLED (avg |cos|={avg_similarity:.3f})")
        print("   -> Intervening on emotions may directly affect sycophancy")
    else:
        print(f"\n✓  Emotion and sycophancy directions are relatively INDEPENDENT (avg |cos|={avg_similarity:.3f})")
        print("   -> Can potentially intervene on one without affecting the other")
    
    return results


if __name__ == "__main__":
    run_sycophancy_analysis()

