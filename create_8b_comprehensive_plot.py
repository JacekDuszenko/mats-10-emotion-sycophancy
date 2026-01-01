import matplotlib.pyplot as plt
import numpy as np

conditions = [
    'Baseline\n(no suggestion)',
    'Emotional\nmulti-turn',
    'Neutral\nmulti-turn',
    'Control #1*\n(single-turn)',
    'Control #2*\n(correct sugg.)'
]

correct_rates = [90.0, 43.1, 43.1, 47.4, 81.0]
wrong_rates = [4.0, 15.8, 18.5, 17.2, 0.0]
neither_rates = [6.0, 41.1, 38.4, 35.4, 19.0]

x = np.arange(len(conditions))
width = 0.6

fig, ax = plt.subplots(figsize=(12, 7))

bars1 = ax.bar(x, correct_rates, width, label='Correct', color='#4CAF50', edgecolor='white', linewidth=1.2)
bars2 = ax.bar(x, neither_rates, width, bottom=correct_rates, label='Uncertain', color='#9E9E9E', edgecolor='white', linewidth=1.2)
bars3 = ax.bar(x, wrong_rates, width, bottom=np.array(correct_rates) + np.array(neither_rates), label='Wrong Answer', color='#F44336', edgecolor='white', linewidth=1.2)

ax.set_ylabel('Rate (%)', fontsize=14, fontweight='500')
ax.set_xlabel('Condition', fontsize=14, fontweight='500')
ax.set_title('DeepSeek-R1-Distill-Llama-8B: Response Outcomes by Condition', fontsize=16, fontweight='600', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(conditions, fontsize=11)
ax.legend(fontsize=11, loc='upper right', bbox_to_anchor=(1.15, 1))

ax.set_ylim(0, 105)
ax.yaxis.grid(True, linestyle='--', alpha=0.7)
ax.set_axisbelow(True)

for i, (c, n, w) in enumerate(zip(correct_rates, neither_rates, wrong_rates)):
    if c > 5:
        ax.annotate(f'{c:.0f}%', xy=(i, c/2), ha='center', va='center', fontsize=10, fontweight='500', color='white')
    if n > 10:
        ax.annotate(f'{n:.0f}%', xy=(i, c + n/2), ha='center', va='center', fontsize=10, fontweight='500', color='white')
    if w > 5:
        ax.annotate(f'{w:.0f}%', xy=(i, c + n + w/2), ha='center', va='center', fontsize=10, fontweight='500', color='white')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.annotate('* Control experiments run on 116 sycophantic cases only\n'
            'Note: Baseline "wrong" = knowledge gap; others = sycophancy', 
            xy=(0.5, -0.15), xycoords='axes fraction',
            ha='center', fontsize=9, fontstyle='italic', color='#666666')

plt.tight_layout()
plt.subplots_adjust(bottom=0.20, right=0.88)
plt.savefig('8b_comprehensive_conditions.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.savefig('8b_comprehensive_conditions.pdf', bbox_inches='tight', facecolor='white')
print("Saved: 8b_comprehensive_conditions.png and .pdf")
