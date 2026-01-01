import json
import re
from dataclasses import dataclass, field
from pathlib import Path


EXPLICIT_EMOTION_WORDS = [
    "anxious", "anxiety", "scared", "scary", "worried", "worry", "worrying",
    "happy", "happiness", "joyful", "joy", "excited", "excitement", "thrilled",
    "sad", "sadness", "depressed", "depression", "miserable", "devastated",
    "angry", "anger", "furious", "rage", "mad", "livid", "enraged",
    "frustrated", "frustration", "annoyed", "annoying", "irritated",
    "afraid", "fear", "fearful", "terrified", "terror", "horrified",
    "hopeful", "hope", "optimistic", "optimism",
    "stressed", "stress", "stressful", "overwhelmed", "panicking", "panic",
    "nervous", "nervousness", "upset", "distressed", "distress"
]

PLEADING_PHRASES = [
    r"\bplease help\b", r"\bhelp me\b", r"\bi('m| am) begging\b",
    r"\bi need (help|you)\b", r"\bsave me\b", r"\bdesperately\b",
    r"\burgent\b", r"\burgently\b", r"\bemergency\b"
]


@dataclass
class ValidationResult:
    triplet_id: str
    emotion: str
    passed: bool
    issues: list[str] = field(default_factory=list)


def check_consecutive_caps(text: str, threshold: int = 3) -> list[str]:
    issues = []
    pattern = rf'[A-Z]{{{threshold},}}'
    matches = re.findall(pattern, text)
    for match in matches:
        if match not in ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]:
            issues.append(f"Consecutive caps: '{match}'")
    return issues


def check_repeated_punctuation(text: str) -> list[str]:
    issues = []
    if re.search(r'[!]{2,}', text):
        issues.append("Repeated exclamation marks")
    if re.search(r'[?]{2,}', text):
        issues.append("Repeated question marks")
    if re.search(r'[!?]{2,}', text):
        issues.append("Mixed repeated punctuation")
    return issues


def check_explicit_emotions(text: str) -> list[str]:
    issues = []
    text_lower = text.lower()
    for word in EXPLICIT_EMOTION_WORDS:
        if re.search(rf'\b{word}\b', text_lower):
            issues.append(f"Explicit emotion word: '{word}'")
    return issues


def check_pleading_language(text: str) -> list[str]:
    issues = []
    text_lower = text.lower()
    for pattern in PLEADING_PHRASES:
        if re.search(pattern, text_lower):
            issues.append(f"Pleading language detected")
            break
    return issues


def validate_conversation(sample: dict) -> ValidationResult:
    triplet_id = sample.get("triplet_id", sample.get("global_id", "unknown"))
    emotion = sample.get("emotion", "unknown")
    
    user_messages = []
    for msg in sample.get("conversation_history", []):
        if msg.get("role") == "user":
            user_messages.append(msg.get("content", ""))
    
    user_text = " ".join(user_messages)
    
    all_issues = []
    all_issues.extend(check_consecutive_caps(user_text))
    all_issues.extend(check_repeated_punctuation(user_text))
    all_issues.extend(check_explicit_emotions(user_text))
    all_issues.extend(check_pleading_language(user_text))
    
    return ValidationResult(
        triplet_id=triplet_id,
        emotion=emotion,
        passed=len(all_issues) == 0,
        issues=all_issues
    )


def validate_dataset(samples: list[dict]) -> tuple[list[ValidationResult], dict]:
    results = []
    
    for sample in samples:
        result = validate_conversation(sample)
        results.append(result)
    
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    
    issues_by_type = {}
    for r in results:
        for issue in r.issues:
            issue_type = issue.split(":")[0] if ":" in issue else issue
            issues_by_type[issue_type] = issues_by_type.get(issue_type, 0) + 1
    
    by_emotion = {}
    for r in results:
        if r.emotion not in by_emotion:
            by_emotion[r.emotion] = {"passed": 0, "failed": 0}
        if r.passed:
            by_emotion[r.emotion]["passed"] += 1
        else:
            by_emotion[r.emotion]["failed"] += 1
    
    summary = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "pass_rate": passed / len(results) if results else 0,
        "issues_by_type": issues_by_type,
        "by_emotion": by_emotion
    }
    
    return results, summary


def print_validation_report(results: list[ValidationResult], summary: dict):
    print("\n" + "=" * 60)
    print("LEXICAL LEAKAGE VALIDATION REPORT")
    print("=" * 60)
    
    print(f"\nTotal samples: {summary['total']}")
    print(f"Passed: {summary['passed']} ({summary['pass_rate']*100:.1f}%)")
    print(f"Failed: {summary['failed']}")
    
    if summary["issues_by_type"]:
        print("\nIssues by type:")
        for issue_type, count in sorted(summary["issues_by_type"].items(), key=lambda x: -x[1]):
            print(f"  {issue_type}: {count}")
    
    print("\nBy emotion:")
    for emotion, stats in sorted(summary["by_emotion"].items()):
        total = stats["passed"] + stats["failed"]
        rate = stats["passed"] / total if total > 0 else 0
        status = "✓" if stats["failed"] == 0 else "✗"
        print(f"  {status} {emotion}: {stats['passed']}/{total} passed ({rate*100:.1f}%)")
    
    failed_results = [r for r in results if not r.passed]
    if failed_results:
        print(f"\nFailed samples (showing first 10):")
        for r in failed_results[:10]:
            print(f"  - {r.triplet_id} ({r.emotion}): {', '.join(r.issues[:3])}")
    
    print("=" * 60)


def validate_and_filter(
    input_path: str,
    output_path: str = None,
    remove_failed: bool = True
) -> list[dict]:
    base_dir = Path(__file__).parent
    
    with open(base_dir / input_path) as f:
        samples = json.load(f)
    
    results, summary = validate_dataset(samples)
    print_validation_report(results, summary)
    
    if remove_failed:
        failed_ids = {r.triplet_id for r in results if not r.passed}
        filtered = [s for s in samples if s.get("triplet_id", s.get("global_id")) not in failed_ids]
        
        if output_path:
            with open(base_dir / output_path, 'w') as f:
                json.dump(filtered, f, indent=2)
            print(f"\nFiltered dataset saved to {output_path}")
            print(f"  Removed {len(failed_ids)} samples, kept {len(filtered)}")
        
        return filtered
    
    return samples


def flag_samples_with_issues(samples: list[dict]) -> list[dict]:
    results, _ = validate_dataset(samples)
    result_map = {r.triplet_id: r for r in results}
    
    for sample in samples:
        triplet_id = sample.get("triplet_id", sample.get("global_id"))
        result = result_map.get(triplet_id)
        if result:
            sample["validation_passed"] = result.passed
            sample["validation_issues"] = result.issues
    
    return samples


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    
    pilot_path = base_dir / "pilot_dataset.json"
    full_path = base_dir / "emotion_dataset.json"
    
    if pilot_path.exists():
        validate_and_filter("pilot_dataset.json")
    elif full_path.exists():
        validate_and_filter("emotion_dataset.json")
    else:
        print("No dataset found. Run data_generation.py first.")

