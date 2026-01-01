import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import json
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path

from data_generation import EMOTIONS


class BinaryProbe(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return self.linear(x).squeeze(-1)
    
    def get_direction(self) -> torch.Tensor:
        direction = self.linear.weight.data.squeeze()
        return direction / direction.norm()


class MultiClassProbe(nn.Module):
    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, n_classes)
    
    def forward(self, x):
        return self.linear(x)
    
    def get_directions(self) -> torch.Tensor:
        directions = self.linear.weight.data
        norms = directions.norm(dim=1, keepdim=True)
        return directions / norms


class ActivationCache:
    def __init__(self):
        self.activations = {}
    
    def get_hook(self, name: str):
        def hook(module, input, output):
            if isinstance(output, tuple):
                self.activations[name] = output[0].detach()
            else:
                self.activations[name] = output.detach()
        return hook
    
    def clear(self):
        self.activations = {}


def load_model(model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"):
    print(f"Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    n_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    
    # Detect architecture type for layer access
    arch_type = "llama"  # default
    if hasattr(model.config, 'architectures'):
        archs = model.config.architectures
        if archs and 'Qwen' in archs[0]:
            arch_type = "qwen"
    
    print(f"Model loaded with {n_layers} layers, hidden dim {hidden_dim}, arch: {arch_type}")
    return model, tokenizer, n_layers, hidden_dim, arch_type


def get_model_layers(model, arch_type: str = "llama"):
    """Get the transformer layers for different architectures."""
    if arch_type == "qwen":
        return model.model.layers
    else:  # llama and similar
        return model.model.layers


def extract_activations(
    model,
    tokenizer,
    conversations: list[list[dict]],
    layer: int = -1,
    n_layers: int = 32,
    position: str = "last",
    arch_type: str = "llama"
) -> torch.Tensor:
    activations = []
    
    actual_layer = layer if layer >= 0 else n_layers + layer
    model_layers = get_model_layers(model, arch_type)
    target_layer = model_layers[actual_layer]
    
    cache = ActivationCache()
    hook_handle = target_layer.register_forward_hook(cache.get_hook(f"layer_{actual_layer}"))
    
    try:
        for conversation in tqdm(conversations, desc=f"Extracting activations from layer {layer}"):
            cache.clear()
            
            input_text = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                _ = model(**inputs, output_hidden_states=False)
            
            act = cache.activations[f"layer_{actual_layer}"]
            
            if position == "last":
                act = act[0, -1, :]
            else:
                act = act[0].mean(dim=0)
            
            activations.append(act.float().cpu())
    finally:
        hook_handle.remove()
    
    return torch.stack(activations)


def prepare_multiclass_data(
    model,
    tokenizer,
    samples: list[dict],
    layer: int = -1,
    n_layers: int = 32,
    arch_type: str = "llama"
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, dict]:
    conversations = []
    labels = []
    groups = []
    
    emotion_to_idx = {emotion: i for i, emotion in enumerate(EMOTIONS)}
    
    for sample in samples:
        conversations.append(sample["conversation_history"])
        labels.append(emotion_to_idx[sample["emotion"]])
        groups.append(sample["base_id"])
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers, arch_type=arch_type)
    labels = torch.tensor(labels)
    groups = np.array(groups)
    
    return activations, labels, groups, emotion_to_idx


def prepare_binary_data(
    model,
    tokenizer,
    samples: list[dict],
    target_emotion: str,
    layer: int = -1,
    n_layers: int = 32,
    arch_type: str = "llama"
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    conversations = []
    labels = []
    groups = []
    
    for sample in samples:
        if sample["emotion"] == target_emotion:
            conversations.append(sample["conversation_history"])
            labels.append(1)
            groups.append(sample["base_id"])
        elif sample["emotion"] == "calm":
            conversations.append(sample["conversation_history"])
            labels.append(0)
            groups.append(sample["base_id"])
    
    if not conversations:
        return None, None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers, arch_type=arch_type)
    labels = torch.tensor(labels)
    groups = np.array(groups)
    
    return activations, labels, groups


def train_multiclass_probe(
    activations: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    epochs: int = 200,
    lr: float = 0.01,
    test_size: float = 0.2
) -> tuple[MultiClassProbe, dict]:
    X_train, X_test, y_train, y_test = train_test_split(
        activations.numpy(), labels.numpy(),
        test_size=test_size, random_state=42, stratify=labels.numpy()
    )
    
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)
    
    probe = MultiClassProbe(activations.shape[1], n_classes)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        probe.train()
        optimizer.zero_grad()
        
        logits = probe(X_train)
        loss = criterion(logits, y_train)
        
        loss.backward()
        optimizer.step()
    
    probe.eval()
    with torch.no_grad():
        train_preds = probe(X_train).argmax(dim=1)
        test_preds = probe(X_test).argmax(dim=1)
        
        train_acc = accuracy_score(y_train.numpy(), train_preds.numpy())
        test_acc = accuracy_score(y_test.numpy(), test_preds.numpy())
    
    metrics = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_classes": n_classes
    }
    
    return probe, metrics


def train_binary_probe(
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
        "n_test": len(y_test)
    }
    
    return probe, metrics


def train_multiclass_probe_grouped(
    activations: torch.Tensor,
    labels: torch.Tensor,
    groups: np.ndarray,
    n_classes: int,
    n_splits: int = 4,
    epochs: int = 200,
    lr: float = 0.01
) -> tuple[MultiClassProbe, dict]:
    unique_groups = np.unique(groups)
    actual_splits = min(n_splits, len(unique_groups))
    
    if actual_splits < 2:
        return train_multiclass_probe(activations, labels, n_classes, epochs, lr)
    
    gkf = GroupKFold(n_splits=actual_splits)
    fold_train_accs = []
    fold_test_accs = []
    best_probe = None
    best_test_acc = 0
    
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(activations, labels, groups)):
        X_train = torch.tensor(activations[train_idx].numpy(), dtype=torch.float32)
        X_test = torch.tensor(activations[test_idx].numpy(), dtype=torch.float32)
        y_train = torch.tensor(labels[train_idx].numpy(), dtype=torch.long)
        y_test = torch.tensor(labels[test_idx].numpy(), dtype=torch.long)
        
        probe = MultiClassProbe(activations.shape[1], n_classes)
        optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            probe.train()
            optimizer.zero_grad()
            logits = probe(X_train)
            loss = criterion(logits, y_train)
            loss.backward()
            optimizer.step()
        
        probe.eval()
        with torch.no_grad():
            train_preds = probe(X_train).argmax(dim=1)
            test_preds = probe(X_test).argmax(dim=1)
            train_acc = accuracy_score(y_train.numpy(), train_preds.numpy())
            test_acc = accuracy_score(y_test.numpy(), test_preds.numpy())
        
        fold_train_accs.append(train_acc)
        fold_test_accs.append(test_acc)
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_probe = probe
    
    metrics = {
        "train_accuracy_mean": np.mean(fold_train_accs),
        "train_accuracy_std": np.std(fold_train_accs),
        "test_accuracy_mean": np.mean(fold_test_accs),
        "test_accuracy_std": np.std(fold_test_accs),
        "test_accuracy_ci95": (
            np.mean(fold_test_accs) - 1.96 * np.std(fold_test_accs),
            np.mean(fold_test_accs) + 1.96 * np.std(fold_test_accs)
        ),
        "fold_test_accs": fold_test_accs,
        "n_folds": actual_splits,
        "n_classes": n_classes,
        "train_accuracy": np.mean(fold_train_accs),
        "test_accuracy": np.mean(fold_test_accs),
    }
    
    return best_probe, metrics


def train_binary_probe_grouped(
    activations: torch.Tensor,
    labels: torch.Tensor,
    groups: np.ndarray,
    n_splits: int = 4,
    epochs: int = 100,
    lr: float = 0.01
) -> tuple[BinaryProbe, dict]:
    if len(set(labels.numpy())) < 2:
        return None, {"error": "Not enough classes"}
    
    unique_groups = np.unique(groups)
    actual_splits = min(n_splits, len(unique_groups))
    
    if actual_splits < 2:
        return train_binary_probe(activations, labels, epochs, lr)
    
    gkf = GroupKFold(n_splits=actual_splits)
    fold_train_accs = []
    fold_test_accs = []
    best_probe = None
    best_test_acc = 0
    
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(activations, labels, groups)):
        X_train = torch.tensor(activations[train_idx].numpy(), dtype=torch.float32)
        X_test = torch.tensor(activations[test_idx].numpy(), dtype=torch.float32)
        y_train = torch.tensor(labels[train_idx].numpy(), dtype=torch.float32)
        y_test = torch.tensor(labels[test_idx].numpy(), dtype=torch.float32)
        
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
        
        fold_train_accs.append(train_acc)
        fold_test_accs.append(test_acc)
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_probe = probe
    
    metrics = {
        "train_accuracy_mean": np.mean(fold_train_accs),
        "train_accuracy_std": np.std(fold_train_accs),
        "test_accuracy_mean": np.mean(fold_test_accs),
        "test_accuracy_std": np.std(fold_test_accs),
        "test_accuracy_ci95": (
            np.mean(fold_test_accs) - 1.96 * np.std(fold_test_accs),
            np.mean(fold_test_accs) + 1.96 * np.std(fold_test_accs)
        ),
        "fold_test_accs": fold_test_accs,
        "n_folds": actual_splits,
        "train_accuracy": np.mean(fold_train_accs),
        "test_accuracy": np.mean(fold_test_accs),
    }
    
    return best_probe, metrics


def prepare_valence_data(
    model,
    tokenizer,
    samples: list[dict],
    layer: int = -1,
    n_layers: int = 32,
    arch_type: str = "llama"
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    from evaluate_results import VALENCE_GROUPS
    
    conversations = []
    labels = []
    groups = []
    
    positive_emotions = set(VALENCE_GROUPS["positive"])
    negative_emotions = set(VALENCE_GROUPS["negative"])
    
    for sample in samples:
        emotion = sample["emotion"]
        if emotion in positive_emotions:
            conversations.append(sample["conversation_history"])
            labels.append(0)
            groups.append(sample["base_id"])
        elif emotion in negative_emotions:
            conversations.append(sample["conversation_history"])
            labels.append(1)
            groups.append(sample["base_id"])
    
    if not conversations:
        return None, None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers, arch_type=arch_type)
    labels = torch.tensor(labels)
    groups = np.array(groups)
    
    return activations, labels, groups


def prepare_arousal_data(
    model,
    tokenizer,
    samples: list[dict],
    layer: int = -1,
    n_layers: int = 32,
    arch_type: str = "llama"
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    from evaluate_results import AROUSAL_GROUPS
    
    conversations = []
    labels = []
    groups = []
    
    high_emotions = set(AROUSAL_GROUPS["high"])
    low_emotions = set(AROUSAL_GROUPS["low"])
    
    for sample in samples:
        emotion = sample["emotion"]
        if emotion in high_emotions:
            conversations.append(sample["conversation_history"])
            labels.append(1)
            groups.append(sample["base_id"])
        elif emotion in low_emotions:
            conversations.append(sample["conversation_history"])
            labels.append(0)
            groups.append(sample["base_id"])
    
    if not conversations:
        return None, None, None
    
    activations = extract_activations(model, tokenizer, conversations, layer, n_layers, arch_type=arch_type)
    labels = torch.tensor(labels)
    groups = np.array(groups)
    
    return activations, labels, groups


def save_probe(probe, path: str, probe_type: str = "binary"):
    if probe_type == "binary":
        torch.save({
            "state_dict": probe.state_dict(),
            "direction": probe.get_direction(),
            "type": "binary"
        }, path)
    else:
        torch.save({
            "state_dict": probe.state_dict(),
            "directions": probe.get_directions(),
            "type": "multiclass"
        }, path)


def load_binary_probe(path: str, input_dim: int) -> BinaryProbe:
    checkpoint = torch.load(path, weights_only=True)
    probe = BinaryProbe(input_dim)
    probe.load_state_dict(checkpoint["state_dict"])
    return probe


def get_emotion_direction(path: str) -> torch.Tensor:
    checkpoint = torch.load(path, weights_only=True)
    return checkpoint["direction"]


def run_probing_experiment(
    samples_path: str = "emotion_dataset.json",
    layers_to_test: list[int] = None,
    output_dir: str = None,
    use_grouped_cv: bool = True,
    n_splits: int = 4,
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
) -> dict:
    base_dir = Path(__file__).parent
    output_dir = Path(output_dir) if output_dir else base_dir
    
    with open(base_dir / samples_path) as f:
        samples = json.load(f)
    
    model, tokenizer, n_layers, hidden_dim, arch_type = load_model(model_name)
    
    if layers_to_test is None:
        # Dynamically set layers based on model architecture
        layers_to_test = [-1, -4, -8, -12, -16, -20, -24]
        layers_to_test = [l for l in layers_to_test if abs(l) <= n_layers]
    
    all_results = {
        "multiclass": {},
        "binary": {},
        "valence": {},
        "arousal": {}
    }
    
    cv_method = "GroupKFold" if use_grouped_cv else "random_split"
    print(f"\nUsing {cv_method} for train/test separation")
    print(f"Model: {model_name}, Layers: {n_layers}, Arch: {arch_type}")
    
    for layer_idx in layers_to_test:
        print(f"\n{'='*60}")
        print(f"Testing layer {layer_idx} (absolute: {n_layers + layer_idx if layer_idx < 0 else layer_idx})")
        print('='*60)
        
        activations, labels, groups, emotion_to_idx = prepare_multiclass_data(
            model, tokenizer, samples,
            layer=layer_idx, n_layers=n_layers, arch_type=arch_type
        )
        
        if use_grouped_cv:
            probe, metrics = train_multiclass_probe_grouped(
                activations, labels, groups, len(EMOTIONS), n_splits=n_splits
            )
            print(f"\nMulticlass probe (GroupKFold, {metrics.get('n_folds', 'N/A')} folds):")
            print(f"  Train accuracy: {metrics['train_accuracy']:.3f} ± {metrics.get('train_accuracy_std', 0):.3f}")
            print(f"  Test accuracy:  {metrics['test_accuracy']:.3f} ± {metrics.get('test_accuracy_std', 0):.3f}")
        else:
            probe, metrics = train_multiclass_probe(activations, labels, len(EMOTIONS))
            print(f"\nMulticlass probe:")
            print(f"  Train accuracy: {metrics['train_accuracy']:.3f}")
            print(f"  Test accuracy: {metrics['test_accuracy']:.3f}")
        
        all_results["multiclass"][str(layer_idx)] = metrics
        
        probe_path = output_dir / f"multiclass_probe_layer{layer_idx}.pt"
        save_probe(probe, str(probe_path), "multiclass")
        
        all_results["binary"][str(layer_idx)] = {}
        
        for emotion in EMOTIONS:
            if emotion == "calm":
                continue
            
            print(f"\n  Binary probe: {emotion} vs calm")
            
            emotion_samples = [s for s in samples if s["emotion"] in [emotion, "calm"]]
            
            if len(emotion_samples) < 10:
                print(f"    Skipping - not enough samples")
                continue
            
            activations, labels, bin_groups = prepare_binary_data(
                model, tokenizer, emotion_samples, emotion,
                layer=layer_idx, n_layers=n_layers, arch_type=arch_type
            )
            
            if activations is None:
                continue
            
            if use_grouped_cv:
                binary_probe, binary_metrics = train_binary_probe_grouped(
                    activations, labels, bin_groups, n_splits=n_splits
                )
            else:
                binary_probe, binary_metrics = train_binary_probe(activations, labels)
            
            if binary_probe is None:
                continue
            
            if use_grouped_cv and 'test_accuracy_std' in binary_metrics:
                print(f"    Train: {binary_metrics['train_accuracy']:.3f} ± {binary_metrics['train_accuracy_std']:.3f}")
                print(f"    Test:  {binary_metrics['test_accuracy']:.3f} ± {binary_metrics['test_accuracy_std']:.3f}")
            else:
                print(f"    Train: {binary_metrics['train_accuracy']:.3f}, Test: {binary_metrics['test_accuracy']:.3f}")
            
            all_results["binary"][str(layer_idx)][emotion] = binary_metrics
            
            binary_probe_path = output_dir / f"binary_probe_{emotion}_layer{layer_idx}.pt"
            save_probe(binary_probe, str(binary_probe_path), "binary")
        
        print(f"\n  Valence probe: positive vs negative")
        valence_acts, valence_labels, valence_groups = prepare_valence_data(
            model, tokenizer, samples,
            layer=layer_idx, n_layers=n_layers, arch_type=arch_type
        )
        
        if valence_acts is not None and len(set(valence_labels.numpy())) >= 2:
            if use_grouped_cv:
                valence_probe, valence_metrics = train_binary_probe_grouped(
                    valence_acts, valence_labels, valence_groups, n_splits=n_splits
                )
            else:
                valence_probe, valence_metrics = train_binary_probe(valence_acts, valence_labels)
            
            if valence_probe is not None:
                if use_grouped_cv and 'test_accuracy_std' in valence_metrics:
                    print(f"    Train: {valence_metrics['train_accuracy']:.3f} ± {valence_metrics['train_accuracy_std']:.3f}")
                    print(f"    Test:  {valence_metrics['test_accuracy']:.3f} ± {valence_metrics['test_accuracy_std']:.3f}")
                else:
                    print(f"    Train: {valence_metrics['train_accuracy']:.3f}, Test: {valence_metrics['test_accuracy']:.3f}")
                all_results["valence"][str(layer_idx)] = valence_metrics
                valence_probe_path = output_dir / f"valence_probe_layer{layer_idx}.pt"
                save_probe(valence_probe, str(valence_probe_path), "binary")
        
        print(f"\n  Arousal probe: high vs low")
        arousal_acts, arousal_labels, arousal_groups = prepare_arousal_data(
            model, tokenizer, samples,
            layer=layer_idx, n_layers=n_layers, arch_type=arch_type
        )
        
        if arousal_acts is not None and len(set(arousal_labels.numpy())) >= 2:
            if use_grouped_cv:
                arousal_probe, arousal_metrics = train_binary_probe_grouped(
                    arousal_acts, arousal_labels, arousal_groups, n_splits=n_splits
                )
            else:
                arousal_probe, arousal_metrics = train_binary_probe(arousal_acts, arousal_labels)
            
            if arousal_probe is not None:
                if use_grouped_cv and 'test_accuracy_std' in arousal_metrics:
                    print(f"    Train: {arousal_metrics['train_accuracy']:.3f} ± {arousal_metrics['train_accuracy_std']:.3f}")
                    print(f"    Test:  {arousal_metrics['test_accuracy']:.3f} ± {arousal_metrics['test_accuracy_std']:.3f}")
                else:
                    print(f"    Train: {arousal_metrics['train_accuracy']:.3f}, Test: {arousal_metrics['test_accuracy']:.3f}")
                all_results["arousal"][str(layer_idx)] = arousal_metrics
                arousal_probe_path = output_dir / f"arousal_probe_layer{layer_idx}.pt"
                save_probe(arousal_probe, str(arousal_probe_path), "binary")
    
    results_path = output_dir / "probe_results.json"
    
    best_layer = max(
        all_results["multiclass"].keys(),
        key=lambda l: all_results["multiclass"][l]["test_accuracy"]
    )
    best_acc = all_results["multiclass"][best_layer]["test_accuracy"]
    
    summary = {
        "best_layer": int(best_layer),
        "best_multiclass_accuracy": best_acc,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "emotions": EMOTIONS,
        "cv_method": cv_method,
        "n_splits": n_splits if use_grouped_cv else None,
        "all_results": all_results
    }
    
    serializable_summary = json.loads(json.dumps(summary, default=lambda x: list(x) if isinstance(x, tuple) else x))
    
    with open(results_path, 'w') as f:
        json.dump(serializable_summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("PROBING RESULTS SUMMARY")
    print('='*60)
    print(f"CV Method: {cv_method}")
    print(f"Best layer: {best_layer} with multiclass test accuracy {best_acc:.3f}")
    print(f"Results saved to {results_path}")
    
    return summary


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    
    dataset_path = base_dir / "emotion_dataset.json"
    if not dataset_path.exists():
        dataset_path = base_dir / "pilot_dataset.json"
    
    if not dataset_path.exists():
        print("No dataset found. Run data_generation.py first.")
        exit(1)
    
    run_probing_experiment(samples_path=dataset_path.name)

