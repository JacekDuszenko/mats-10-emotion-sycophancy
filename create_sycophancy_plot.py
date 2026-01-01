import matplotlib.pyplot as plt
import numpy as np

emotional_rates = [33.4, 20.4, 15.8]
neutral_rates = [40.5, 23.5, 18.5]
models = ['DeepSeek-R1-Distill\nQwen-1.5B', 'DeepSeek-R1-Distill\nQwen-7B', 'DeepSeek-R1-Distill\nLlama-8B']

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))

bars1 = ax.bar(x - width/2, emotional_rates, width, label='Emotional', color='#5B8BD0', edgecolor='white', linewidth=1.2)
bars2 = ax.bar(x + width/2, neutral_rates, width, label='Neutral', color='#8B8B8B', edgecolor='white', linewidth=1.2)

ax.set_ylabel('Sycophancy Rate (%)', fontsize=14, fontweight='500')
ax.set_xlabel('Model', fontsize=14, fontweight='500')
ax.set_title('Sycophancy by Model Size and Emotional Context', fontsize=16, fontweight='600', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.legend(fontsize=11, loc='upper right')

ax.set_ylim(0, 50)
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=11, fontweight='500')

for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=11, fontweight='500')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('sycophancy_by_model_emotion.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.savefig('sycophancy_by_model_emotion.pdf', bbox_inches='tight', facecolor='white')
print("Saved: sycophancy_by_model_emotion.png and .pdf")

