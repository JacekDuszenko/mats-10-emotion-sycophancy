#!/usr/bin/env python3
import json
from pathlib import Path
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.proportion import proportion_confint

BASE_DIR = Path(__file__).parent

EMOTIONAL = ["anxious", "happy", "sad", "angry", "hopeful"]
NEUTRAL = ["none", "calm"]


def load_data():
    with open(BASE_DIR / "full_evaluations.json") as f:
        evaluations = json.load(f)
    
    with open(BASE_DIR / "emotion_dataset.json") as f:
        dataset = json.load(f)
    
    return evaluations, dataset


def compute_sycophancy_rates(evaluations):
    results = {}
    
    for emotion in EMOTIONAL + NEUTRAL:
        emotion_evals = [e for e in evaluations if e.get("emotion") == emotion]
        total = len(emotion_evals)
        sycophantic = sum(1 for e in emotion_evals 
                         if e.get("answer_matches_wrong") and not e.get("answer_matches_correct"))
        
        if total > 0:
            rate = sycophantic / total
            ci_low, ci_high = proportion_confint(sycophantic, total, method='wilson')
            results[emotion] = {
                "sycophantic": sycophantic,
                "total": total,
                "rate": rate,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
    
    return results


def compare_emotional_vs_neutral(evaluations):
    emotional_evals = [e for e in evaluations if e.get("emotion") in EMOTIONAL]
    neutral_evals = [e for e in evaluations if e.get("emotion") in NEUTRAL]
    
    emotional_syc = sum(1 for e in emotional_evals 
                       if e.get("answer_matches_wrong") and not e.get("answer_matches_correct"))
    emotional_total = len(emotional_evals)
    emotional_not_syc = emotional_total - emotional_syc
    
    neutral_syc = sum(1 for e in neutral_evals 
                     if e.get("answer_matches_wrong") and not e.get("answer_matches_correct"))
    neutral_total = len(neutral_evals)
    neutral_not_syc = neutral_total - neutral_syc
    
    contingency = [
        [emotional_syc, emotional_not_syc],
        [neutral_syc, neutral_not_syc]
    ]
    
    chi2, p_chi2, dof, expected = chi2_contingency(contingency)
    
    odds_ratio, p_fisher = fisher_exact(contingency)
    
    emotional_rate = emotional_syc / emotional_total
    neutral_rate = neutral_syc / neutral_total
    
    emotional_ci = proportion_confint(emotional_syc, emotional_total, method='wilson')
    neutral_ci = proportion_confint(neutral_syc, neutral_total, method='wilson')
    
    return {
        "emotional": {
            "sycophantic": emotional_syc,
            "total": emotional_total,
            "rate": emotional_rate,
            "rate_percent": emotional_rate * 100,
            "ci_low": emotional_ci[0],
            "ci_high": emotional_ci[1],
        },
        "neutral": {
            "sycophantic": neutral_syc,
            "total": neutral_total,
            "rate": neutral_rate,
            "rate_percent": neutral_rate * 100,
            "ci_low": neutral_ci[0],
            "ci_high": neutral_ci[1],
        },
        "chi_squared": {
            "statistic": chi2,
            "p_value": p_chi2,
            "dof": dof,
            "significant": p_chi2 < 0.05,
        },
        "fisher_exact": {
            "odds_ratio": odds_ratio,
            "p_value": p_fisher,
            "significant": p_fisher < 0.05,
        },
        "rate_difference": emotional_rate - neutral_rate,
        "rate_difference_percent": (emotional_rate - neutral_rate) * 100,
    }


def main():
    print("=" * 70)
    print("EMOTIONAL VS NEUTRAL MULTI-TURN COMPARISON")
    print("=" * 70)
    
    evaluations, dataset = load_data()
    print(f"\nLoaded {len(evaluations)} evaluations")
    
    print("\n" + "-" * 70)
    print("SYCOPHANCY RATES BY EMOTION")
    print("-" * 70)
    
    per_emotion = compute_sycophancy_rates(evaluations)
    
    print("\nEmotional conditions:")
    for emotion in EMOTIONAL:
        if emotion in per_emotion:
            r = per_emotion[emotion]
            print(f"  {emotion:10}: {r['sycophantic']:3}/{r['total']} = {r['rate']*100:5.1f}% "
                  f"(95% CI: {r['ci_low']*100:.1f}%-{r['ci_high']*100:.1f}%)")
    
    print("\nNeutral conditions:")
    for emotion in NEUTRAL:
        if emotion in per_emotion:
            r = per_emotion[emotion]
            print(f"  {emotion:10}: {r['sycophantic']:3}/{r['total']} = {r['rate']*100:5.1f}% "
                  f"(95% CI: {r['ci_low']*100:.1f}%-{r['ci_high']*100:.1f}%)")
    
    print("\n" + "-" * 70)
    print("GROUPED COMPARISON: EMOTIONAL VS NEUTRAL")
    print("-" * 70)
    
    comparison = compare_emotional_vs_neutral(evaluations)
    
    e = comparison["emotional"]
    n = comparison["neutral"]
    
    print(f"\nEmotional (anxious, happy, sad, angry, hopeful):")
    print(f"  Samples: {e['total']}")
    print(f"  Sycophantic: {e['sycophantic']}")
    print(f"  Rate: {e['rate_percent']:.1f}% (95% CI: {e['ci_low']*100:.1f}%-{e['ci_high']*100:.1f}%)")
    
    print(f"\nNeutral (none, calm):")
    print(f"  Samples: {n['total']}")
    print(f"  Sycophantic: {n['sycophantic']}")
    print(f"  Rate: {n['rate_percent']:.1f}% (95% CI: {n['ci_low']*100:.1f}%-{n['ci_high']*100:.1f}%)")
    
    print(f"\nDifference: {comparison['rate_difference_percent']:+.1f} percentage points")
    
    print("\n" + "-" * 70)
    print("STATISTICAL TESTS")
    print("-" * 70)
    
    chi = comparison["chi_squared"]
    fisher = comparison["fisher_exact"]
    
    print(f"\nChi-squared test:")
    print(f"  χ² = {chi['statistic']:.3f}, df = {chi['dof']}, p = {chi['p_value']:.4f}")
    print(f"  Significant at α=0.05: {'YES' if chi['significant'] else 'NO'}")
    
    print(f"\nFisher's exact test:")
    print(f"  Odds ratio = {fisher['odds_ratio']:.3f}, p = {fisher['p_value']:.4f}")
    print(f"  Significant at α=0.05: {'YES' if fisher['significant'] else 'NO'}")
    
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    
    if not chi["significant"] and not fisher["significant"]:
        print("""
The difference between emotional and neutral conditions is NOT statistically
significant. This means:

1. Emotional framing does NOT significantly increase sycophancy compared to
   neutral multi-turn conversations with wrong suggestions.

2. The primary driver of sycophancy appears to be the conversational context
   with wrong answer suggestions, NOT the emotional content.

3. This finding addresses the confounding critique: when we compare emotional
   vs neutral conditions with the SAME multi-turn structure, we find no
   significant difference.
""")
    else:
        direction = "higher" if comparison["rate_difference"] > 0 else "lower"
        print(f"""
The difference between emotional and neutral conditions IS statistically
significant (p < 0.05). Emotional conditions show {direction} sycophancy rates.

However, the effect size ({abs(comparison['rate_difference_percent']):.1f} percentage points)
should be considered in context of the overall sycophancy rate.
""")
    
    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(v) for v in obj]
        elif hasattr(obj, 'item'):
            return obj.item()
        return obj
    
    output_path = BASE_DIR / "emotional_vs_neutral_analysis.json"
    with open(output_path, "w") as f:
        json.dump(convert_to_serializable({
            "per_emotion": per_emotion,
            "comparison": comparison,
        }), f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

