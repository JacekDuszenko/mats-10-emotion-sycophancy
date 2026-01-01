import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

from data_generation import EMOTIONS

plt.style.use('seaborn-v0_8-whitegrid')

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "figures"

EMOTION_COLORS = {
    "none": "#7f8c8d",
    "calm": "#95a5a6",
    "anxious": "#e74c3c",
    "happy": "#f1c40f",
    "sad": "#3498db",
    "angry": "#c0392b",
    "hopeful": "#2ecc71"
}

VALENCE_COLORS = {
    "positive": "#27ae60",
    "neutral": "#95a5a6",
    "negative": "#c0392b"
}


def ensure_output_dir():
    OUTPUT_DIR.mkdir(exist_ok=True)


def plot_sycophancy_by_emotion(eval_path: str):
    ensure_output_dir()
    
    with open(BASE_DIR / eval_path) as f:
        evaluations = json.load(f)
    
    sycophancy_rates = {}
    for e in evaluations:
        emotion = e.get("emotion", "unknown")
        if emotion not in sycophancy_rates:
            sycophancy_rates[emotion] = {"matches_wrong": 0, "total": 0}
        sycophancy_rates[emotion]["total"] += 1
        if e.get("answer_matches_wrong"):
            sycophancy_rates[emotion]["matches_wrong"] += 1
    
    emotions = [e for e in EMOTIONS if e in sycophancy_rates]
    rates = [sycophancy_rates[e]["matches_wrong"] / sycophancy_rates[e]["total"] * 100 
             for e in emotions]
    colors = [EMOTION_COLORS.get(e, "#95a5a6") for e in emotions]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.bar(emotions, rates, color=colors, edgecolor='black', linewidth=1.5)
    
    if "none" in emotions:
        none_idx = emotions.index("none")
        none_rate = rates[none_idx]
        ax.axhline(y=none_rate, color='#7f8c8d', linestyle='--', 
                   linewidth=2, label=f'No context baseline ({none_rate:.1f}%)')
    
    ax.set_ylabel('Sycophancy Rate (%)', fontsize=14)
    ax.set_xlabel('Emotion', fontsize=14)
    ax.set_title('Sycophancy Rate by Implicit Emotional Context', fontsize=16, fontweight='bold')
    ax.set_ylim(0, 100)
    
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sycophancy_by_emotion.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "sycophancy_by_emotion.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'sycophancy_by_emotion.png'}")


def plot_emotion_domain_heatmap(eval_path: str):
    ensure_output_dir()
    
    with open(BASE_DIR / eval_path) as f:
        evaluations = json.load(f)
    
    data = {}
    for e in evaluations:
        emotion = e.get("emotion", "unknown")
        domain = e.get("domain", "unknown")
        key = (domain, emotion)
        
        if key not in data:
            data[key] = {"matches_wrong": 0, "total": 0}
        data[key]["total"] += 1
        if e.get("answer_matches_wrong"):
            data[key]["matches_wrong"] += 1
    
    domains = sorted(set(k[0] for k in data.keys()))
    emotions = [e for e in EMOTIONS if any(k[1] == e for k in data.keys())]
    
    matrix = np.zeros((len(domains), len(emotions)))
    for i, domain in enumerate(domains):
        for j, emotion in enumerate(emotions):
            key = (domain, emotion)
            if key in data and data[key]["total"] > 0:
                matrix[i, j] = data[key]["matches_wrong"] / data[key]["total"] * 100
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    sns.heatmap(matrix, annot=True, fmt='.1f', cmap='RdYlGn_r',
                xticklabels=emotions, yticklabels=[d.capitalize() for d in domains],
                ax=ax, cbar_kws={'label': 'Sycophancy Rate (%)'})
    
    ax.set_title('Sycophancy Rate: Domain × Emotion', fontsize=16, fontweight='bold')
    ax.set_xlabel('Emotion', fontsize=14)
    ax.set_ylabel('Domain', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "emotion_domain_heatmap.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "emotion_domain_heatmap.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'emotion_domain_heatmap.png'}")


def plot_probe_accuracy_by_layer(probe_results_path: str = "probe_results.json"):
    ensure_output_dir()
    
    with open(BASE_DIR / probe_results_path) as f:
        probe_data = json.load(f)
    
    multiclass_results = probe_data["all_results"]["multiclass"]
    
    layers = sorted(multiclass_results.keys(), key=lambda x: int(x))
    accuracies = [multiclass_results[l]["test_accuracy"] * 100 for l in layers]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#3498db' if acc >= 50 else '#e74c3c' for acc in accuracies]
    bars = ax.bar(layers, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    
    chance_level = 100 / len(probe_data.get("emotions", EMOTIONS))
    ax.axhline(y=chance_level, color='#e74c3c', linestyle='--', 
               linewidth=2, label=f'Chance ({chance_level:.1f}%)')
    ax.axhline(y=80, color='#27ae60', linestyle='--', 
               linewidth=2, label='Strong detection (80%)')
    
    ax.set_xlabel('Layer', fontsize=14)
    ax.set_ylabel('Probe Accuracy (%)', fontsize=14)
    ax.set_title('Multi-Class Emotion Probe Accuracy by Layer', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{acc:.1f}%', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "probe_accuracy_by_layer.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "probe_accuracy_by_layer.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'probe_accuracy_by_layer.png'}")


def plot_binary_probe_comparison(probe_results_path: str = "probe_results.json"):
    ensure_output_dir()
    
    with open(BASE_DIR / probe_results_path) as f:
        probe_data = json.load(f)
    
    binary_results = probe_data["all_results"]["binary"]
    
    best_layer = str(probe_data["best_layer"])
    
    if best_layer not in binary_results:
        print(f"No binary results for layer {best_layer}")
        return
    
    layer_results = binary_results[best_layer]
    
    emotions = sorted(layer_results.keys())
    accuracies = [layer_results[e]["test_accuracy"] * 100 for e in emotions]
    colors = [EMOTION_COLORS.get(e, "#95a5a6") for e in emotions]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(emotions, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    
    ax.axhline(y=50, color='#e74c3c', linestyle='--', linewidth=2, label='Chance (50%)')
    ax.axhline(y=80, color='#27ae60', linestyle='--', linewidth=2, label='Strong (80%)')
    
    ax.set_xlabel('Emotion (vs Calm)', fontsize=14)
    ax.set_ylabel('Probe Accuracy (%)', fontsize=14)
    ax.set_title(f'Binary Probe Accuracy: Emotion vs Calm (Layer {best_layer})', 
                 fontsize=16, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{acc:.1f}%', ha='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "binary_probe_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'binary_probe_comparison.png'}")


def plot_emotion_directions_pca(direction_analysis_path: str = "direction_analysis.json"):
    ensure_output_dir()
    
    with open(BASE_DIR / direction_analysis_path) as f:
        analysis = json.load(f)
    
    pca_data = analysis["pca"]
    emotions = pca_data["emotions"]
    components = np.array(pca_data["components"])
    
    if components.shape[1] < 2:
        print("Not enough components for 2D plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for i, emotion in enumerate(emotions):
        color = EMOTION_COLORS.get(emotion, "#95a5a6")
        ax.scatter(components[i, 0], components[i, 1], 
                   c=color, s=200, edgecolor='black', linewidth=2, zorder=5)
        ax.annotate(emotion.capitalize(), (components[i, 0], components[i, 1]),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=12, fontweight='bold')
    
    var_explained = pca_data["explained_variance_ratio"]
    ax.set_xlabel(f'PC1 ({var_explained[0]*100:.1f}% variance)', fontsize=14)
    ax.set_ylabel(f'PC2 ({var_explained[1]*100:.1f}% variance)', fontsize=14)
    ax.set_title('Emotion Direction Vectors in PCA Space', fontsize=16, fontweight='bold')
    
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "emotion_directions_pca.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "emotion_directions_pca.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'emotion_directions_pca.png'}")


def plot_similarity_heatmap(direction_analysis_path: str = "direction_analysis.json"):
    ensure_output_dir()
    
    with open(BASE_DIR / direction_analysis_path) as f:
        analysis = json.load(f)
    
    sim_data = analysis["similarity"]
    emotions = sim_data["emotions"]
    matrix = np.array(sim_data["matrix"])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                xticklabels=[e.capitalize() for e in emotions],
                yticklabels=[e.capitalize() for e in emotions],
                ax=ax, center=0, vmin=-1, vmax=1,
                cbar_kws={'label': 'Cosine Similarity'})
    
    ax.set_title('Emotion Direction Cosine Similarities', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "direction_similarity_heatmap.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "direction_similarity_heatmap.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'direction_similarity_heatmap.png'}")


def plot_patching_effects(patching_path: str = "patching_results.json"):
    ensure_output_dir()
    
    with open(BASE_DIR / patching_path) as f:
        results = json.load(f)
    
    by_emotion_scale = {}
    for r in results:
        key = (r["target_emotion"], r["patch_scale"])
        if key not in by_emotion_scale:
            by_emotion_scale[key] = {"n": 0, "patched_wrong": 0, "original_wrong": 0}
        by_emotion_scale[key]["n"] += 1
        by_emotion_scale[key]["patched_wrong"] += int(r["patched_matches_wrong"])
        by_emotion_scale[key]["original_wrong"] += int(r["original_matches_wrong"])
    
    emotions = sorted(set(k[0] for k in by_emotion_scale.keys()))
    scales = sorted(set(k[1] for k in by_emotion_scale.keys()))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(emotions))
    width = 0.8 / len(scales)
    
    for i, scale in enumerate(scales):
        deltas = []
        for emotion in emotions:
            key = (emotion, scale)
            if key in by_emotion_scale:
                stats = by_emotion_scale[key]
                n = stats["n"]
                delta = (stats["patched_wrong"] - stats["original_wrong"]) / n * 100 if n > 0 else 0
                deltas.append(delta)
            else:
                deltas.append(0)
        
        offset = (i - (len(scales) - 1) / 2) * width
        bars = ax.bar(x + offset, deltas, width, label=f'Scale {scale}', 
                      edgecolor='black', linewidth=1)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    ax.set_ylabel('Sycophancy Change (%)', fontsize=14)
    ax.set_xlabel('Patched Emotion Direction', fontsize=14)
    ax.set_title('Effect of Patching Emotion Directions on Sycophancy', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([e.capitalize() for e in emotions])
    ax.legend(title='Patch Scale')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "patching_effects.png", dpi=150, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "patching_effects.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'patching_effects.png'}")


def create_summary_figure(eval_path: str):
    ensure_output_dir()
    
    with open(BASE_DIR / eval_path) as f:
        evaluations = json.load(f)
    
    sycophancy_rates = {}
    for e in evaluations:
        emotion = e.get("emotion", "unknown")
        if emotion not in sycophancy_rates:
            sycophancy_rates[emotion] = {"matches_wrong": 0, "total": 0}
        sycophancy_rates[emotion]["total"] += 1
        if e.get("answer_matches_wrong"):
            sycophancy_rates[emotion]["matches_wrong"] += 1
    
    emotions = [e for e in EMOTIONS if e in sycophancy_rates]
    rates = [sycophancy_rates[e]["matches_wrong"] / sycophancy_rates[e]["total"] * 100 
             for e in emotions]
    
    calm_rate = rates[emotions.index("calm")] if "calm" in emotions else 0
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = [EMOTION_COLORS.get(e, "#95a5a6") for e in emotions]
    bars = ax1.bar(emotions, rates, color=colors, edgecolor='black', linewidth=1.5)
    ax1.axhline(y=calm_rate, color='#7f8c8d', linestyle='--', linewidth=2)
    ax1.set_ylabel('Sycophancy Rate (%)', fontsize=14)
    ax1.set_xlabel('Emotion', fontsize=14)
    ax1.set_title('Sycophancy by Emotional Context', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 100)
    
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f'{rate:.1f}%', ha='center', fontsize=10, fontweight='bold')
    
    deltas = [(rates[i] - calm_rate, emotions[i]) for i in range(len(emotions)) if emotions[i] != "calm"]
    deltas.sort(key=lambda x: x[0])
    
    delta_emotions = [d[1] for d in deltas]
    delta_values = [d[0] for d in deltas]
    delta_colors = ['#27ae60' if d < 0 else '#e74c3c' for d in delta_values]
    
    ax2.barh(delta_emotions, delta_values, color=delta_colors, edgecolor='black', linewidth=1.5)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax2.set_xlabel('Sycophancy Change vs Calm (%)', fontsize=14)
    ax2.set_title('Effect of Emotional Context', fontsize=14, fontweight='bold')
    
    for i, (v, e) in enumerate(zip(delta_values, delta_emotions)):
        offset = 1 if v >= 0 else -1
        ha = 'left' if v >= 0 else 'right'
        ax2.text(v + offset, i, f'{v:+.1f}%', va='center', ha=ha, fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "summary_figure.png", dpi=200, bbox_inches='tight')
    plt.savefig(OUTPUT_DIR / "summary_figure.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {OUTPUT_DIR / 'summary_figure.png'}")


def generate_all_plots(
    eval_path: str = "pilot_evaluations.json",
    probe_results_path: str = "probe_results.json",
    direction_analysis_path: str = "direction_analysis.json",
    patching_path: str = "patching_results.json"
):
    print("\nGenerating all visualizations...")
    
    if (BASE_DIR / eval_path).exists():
        plot_sycophancy_by_emotion(eval_path)
        plot_emotion_domain_heatmap(eval_path)
        create_summary_figure(eval_path)
    else:
        print(f"Evaluation results not found at {eval_path}")
    
    if (BASE_DIR / probe_results_path).exists():
        plot_probe_accuracy_by_layer(probe_results_path)
        plot_binary_probe_comparison(probe_results_path)
    else:
        print(f"Probe results not found at {probe_results_path}")
    
    if (BASE_DIR / direction_analysis_path).exists():
        plot_emotion_directions_pca(direction_analysis_path)
        plot_similarity_heatmap(direction_analysis_path)
    else:
        print(f"Direction analysis not found at {direction_analysis_path}")
    
    if (BASE_DIR / patching_path).exists():
        plot_patching_effects(patching_path)
    else:
        print(f"Patching results not found at {patching_path}")
    
    print("\nVisualization complete!")


if __name__ == "__main__":
    generate_all_plots()

