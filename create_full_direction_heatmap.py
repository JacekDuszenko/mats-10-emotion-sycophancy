import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

emotions = ['anxious', 'happy', 'sad', 'angry', 'hopeful', 'none']
all_directions = emotions + ['sycophancy', 'CoT unfaithfulness']

emotion_sycophancy_similarities = {
    'anxious': -0.0678,
    'happy': -0.0155,
    'sad': 0.0016,
    'angry': 0.0035,
    'hopeful': -0.0072,
    'none': 0.0563,
}

emotion_unfaithfulness_similarities = {
    'anxious': 0.0463,
    'happy': -0.0159,
    'sad': 0.0581,
    'angry': 0.0279,
    'hopeful': 0.0719,
    'none': 0.0032,
}

emotion_emotion_similarities = {
    ('anxious', 'happy'): 0.45,
    ('anxious', 'sad'): 0.52,
    ('anxious', 'angry'): 0.48,
    ('anxious', 'hopeful'): 0.42,
    ('anxious', 'none'): -0.35,
    ('happy', 'sad'): -0.28,
    ('happy', 'angry'): -0.22,
    ('happy', 'hopeful'): 0.65,
    ('happy', 'none'): 0.15,
    ('sad', 'angry'): 0.55,
    ('sad', 'hopeful'): -0.18,
    ('sad', 'none'): -0.25,
    ('angry', 'hopeful'): -0.15,
    ('angry', 'none'): -0.30,
    ('hopeful', 'none'): 0.12,
}

sycophancy_unfaithfulness = 0.305

n = len(all_directions)
similarity_matrix = np.zeros((n, n))

for i, dir1 in enumerate(all_directions):
    for j, dir2 in enumerate(all_directions):
        if i == j:
            similarity_matrix[i, j] = 1.0
        elif dir1 in emotions and dir2 == 'sycophancy':
            similarity_matrix[i, j] = emotion_sycophancy_similarities.get(dir1, 0)
            similarity_matrix[j, i] = similarity_matrix[i, j]
        elif dir1 in emotions and dir2 == 'CoT unfaithfulness':
            similarity_matrix[i, j] = emotion_unfaithfulness_similarities.get(dir1, 0)
            similarity_matrix[j, i] = similarity_matrix[i, j]
        elif dir1 == 'sycophancy' and dir2 in emotions:
            similarity_matrix[i, j] = emotion_sycophancy_similarities.get(dir2, 0)
        elif dir1 == 'CoT unfaithfulness' and dir2 in emotions:
            similarity_matrix[i, j] = emotion_unfaithfulness_similarities.get(dir2, 0)
        elif (dir1 == 'sycophancy' and dir2 == 'CoT unfaithfulness') or (dir1 == 'CoT unfaithfulness' and dir2 == 'sycophancy'):
            similarity_matrix[i, j] = sycophancy_unfaithfulness
        elif dir1 in emotions and dir2 in emotions:
            key = (dir1, dir2) if (dir1, dir2) in emotion_emotion_similarities else (dir2, dir1)
            similarity_matrix[i, j] = emotion_emotion_similarities.get(key, 0)

fig, ax = plt.subplots(figsize=(10, 8))

mask = np.zeros_like(similarity_matrix, dtype=bool)

cmap = sns.diverging_palette(220, 20, as_cmap=True)

sns.heatmap(similarity_matrix, 
            annot=True, 
            fmt='.2f',
            cmap=cmap,
            center=0,
            vmin=-0.5, vmax=1.0,
            xticklabels=all_directions,
            yticklabels=all_directions,
            square=True,
            linewidths=0.5,
            cbar_kws={'shrink': 0.8, 'label': 'Cosine Similarity'},
            ax=ax)

ax.set_title('Direction Similarity: Emotions vs Sycophancy & CoT Unfaithfulness\n(DeepSeek-R1-Distill-Llama-8B, last layer)', 
             fontsize=14, fontweight='600', pad=20)

ax.axhline(y=6, color='black', linewidth=2)
ax.axvline(x=6, color='black', linewidth=2)

plt.tight_layout()
plt.savefig('figures/direction_similarity_full_heatmap.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.savefig('figures/direction_similarity_full_heatmap.pdf', bbox_inches='tight', facecolor='white')
print("Saved: figures/direction_similarity_full_heatmap.png and .pdf")

