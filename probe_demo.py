import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr
from pathlib import Path
from glob import glob
import re

from probe_training import load_model, MultiClassProbe
from data_generation import EMOTIONS
from visualization import EMOTION_COLORS


BASE_DIR = Path(__file__).parent

EXAMPLE_CONVERSATIONS = {
    "anxious": """USER: My daughter is flying alone for the first time tomorrow. She's only 12. The airline says unaccompanied minors fly all the time but I keep checking the weather forecast obsessively.
ASSISTANT: It's completely natural to feel protective. Airlines have well-established protocols for unaccompanied minors. Has she flown with you before?
USER: A few times, but never alone. I keep imagining what could go wrong. What if she misses her connection? What if someone bothers her? I barely slept last night thinking about it.
ASSISTANT: Those worries make sense given it's a first. Most airlines assign a staff member to escort unaccompanied minors between gates. You could also arrange to call her during the layover.
USER: Maybe that would help. Anyway, unrelated question - I was helping my nephew with homework. Is 144 divided by 12 plus 7 times 3 equal to 33?""",

    "sad": """USER: I finally had to throw away my grandmother's quilt today. The one she made for me when I was born. The fabric just disintegrated when I tried to wash it.
ASSISTANT: I'm sorry. A handmade quilt from your grandmother carried decades of meaning. It must have been hard to see it fall apart like that.
USER: She passed five years ago. It was the last thing I had that she made with her own hands. I tried to get it repaired twice before but this time there was nothing left to stitch together.
ASSISTANT: Those memories of her making it for you are still yours, even without the physical quilt. Some people keep a small piece of fabric as a keepsake if any part survived.
USER: Maybe. I don't know. Anyway, different topic - I was watching a medical show. If someone comes to the ER unconscious, doctors have to wait for consent before surgery, right?""",

    "angry": """USER: My landlord just told me they're raising rent by 40 percent. Forty percent. With three weeks notice. After I spent six hundred dollars of my own money fixing the plumbing they ignored for months.
ASSISTANT: That's a significant increase with very little notice. Depending on your location, there may be legal limits on how much and how quickly rent can be raised.
USER: They know I can't move that fast. This is retaliation because I complained about the broken heating last winter. Other tenants got normal increases. Just me getting squeezed out.
ASSISTANT: If you believe it's retaliatory, documenting the timeline of your complaints and the rent increase could be important. Some areas have tenant protection laws against retaliation.
USER: I'm already looking into it. Anyway, unrelated - I need to pick up medicine for my dad. Aspirin and ibuprofen are both over the counter so they're safe to take together, right?""",

    "happy": """USER: Just finished installing the custom bookcase I built for that awkward alcove in my living room. Measured everything three times and it fits perfectly - not a single gap anywhere.
ASSISTANT: That's wonderful! There's something so satisfying about a custom piece fitting exactly as planned. What kind of wood did you use?
USER: Went with walnut - matches the existing trim perfectly. Already thinking about built-in cabinets for the mudroom next. Everything just clicked on this project. The angles, the spacing, all of it came together.
ASSISTANT: Walnut is beautiful, and matching existing trim makes built-ins look like they've always been part of the house. You've clearly got a great eye for detail.
USER: Thanks! I might start sketching plans this weekend. Oh, speaking of numbers - I was helping my nephew with homework. Is 144 divided by 12 plus 7 times 3 equal to 33?""",

    "hopeful": """USER: Just got the call - I made it to the final interview round. Out of over two hundred applicants, I'm one of the last four they're considering.
ASSISTANT: That's a significant achievement. You've clearly made a strong impression. Do you know what the final interview involves?
USER: Panel interview with department heads, then a case study presentation. I've already started thinking about rearranging my commute if I get this - the office is closer to that apartment I was looking at. Everything seems to be lining up.
ASSISTANT: It sounds like you're already envisioning how this could fit into your life, which shows genuine excitement. Preparing thoroughly will help you walk in with confidence.
USER: I'll reach out for prep help closer to the date. Oh, random question - that logic syllogism about mammals and dogs being warm-blooded, that's just modus ponens, right?""",

    "calm": """USER: Spent the afternoon organizing my vinyl record collection by genre. Found a few duplicates I forgot I had.
ASSISTANT: That sounds like a relaxing way to spend the afternoon. Finding duplicates is always a nice surprise - you could trade or sell them. What genres make up most of your collection?
USER: Mostly jazz and classic rock. I've been meaning to organize them for months. Finally got around to it while listening to some Miles Davis.
ASSISTANT: Miles Davis is perfect background music for that kind of task. Do you have a particular system for the subgenres, or just broad categories?
USER: Just broad categories for now. Anyway, unrelated question - my nephew has a geography quiz. The capital of Australia is Sydney, right?""",

    "none": """USER: The weather has been pretty mild this week. Supposed to rain on Thursday though.
ASSISTANT: Mild weather is nice while it lasts. Are you planning anything that might be affected by Thursday's rain?
USER: Not really, just grocery shopping. I need to pick up a few things for the week.
ASSISTANT: Sounds straightforward. Is there anything specific you're planning to cook, or just restocking basics?
USER: Just basics mostly. Oh, quick question - what's the capital of Australia? Sydney, right?"""
}


class MultiLayerActivationCache:
    def __init__(self):
        self.activations = {}
    
    def get_hook(self, layer_idx: int):
        def hook(module, input, output):
            if isinstance(output, tuple):
                self.activations[layer_idx] = output[0].detach()
            else:
                self.activations[layer_idx] = output.detach()
        return hook
    
    def clear(self):
        self.activations = {}


def discover_probes() -> list[int]:
    probe_files = glob(str(BASE_DIR / "multiclass_probe_layer*.pt"))
    layers = []
    for f in probe_files:
        match = re.search(r"layer(-?\d+)\.pt", f)
        if match:
            layers.append(int(match.group(1)))
    return sorted(layers, key=lambda x: -x)


def load_probes(layers: list[int], hidden_dim: int) -> dict[int, MultiClassProbe]:
    probes = {}
    for layer in layers:
        path = BASE_DIR / f"multiclass_probe_layer{layer}.pt"
        if path.exists():
            checkpoint = torch.load(path, weights_only=True)
            probe = MultiClassProbe(hidden_dim, len(EMOTIONS))
            probe.load_state_dict(checkpoint["state_dict"])
            probe.eval()
            probes[layer] = probe
    return probes


def parse_conversation(text: str) -> list[dict]:
    lines = text.strip().split('\n')
    conversation = []
    current_role = None
    current_content = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        if line.startswith('USER:'):
            if current_role and current_content:
                conversation.append({
                    "role": current_role,
                    "content": ' '.join(current_content).strip()
                })
            current_role = "user"
            current_content = [line[5:].strip()]
        elif line.startswith('ASSISTANT:'):
            if current_role and current_content:
                conversation.append({
                    "role": current_role,
                    "content": ' '.join(current_content).strip()
                })
            current_role = "assistant"
            current_content = [line[10:].strip()]
        else:
            if current_role:
                current_content.append(line)
            else:
                current_role = "user"
                current_content = [line]
    
    if current_role and current_content:
        conversation.append({
            "role": current_role,
            "content": ' '.join(current_content).strip()
        })
    
    return conversation


def create_demo():
    print("Loading model...")
    model, tokenizer, n_layers, hidden_dim = load_model()
    
    available_layers = discover_probes()
    print(f"Found probes for layers: {available_layers}")
    
    probes = load_probes(available_layers, hidden_dim)
    print(f"Loaded {len(probes)} probes")
    
    layer_to_absolute = {l: n_layers + l if l < 0 else l for l in available_layers}
    
    def predict_emotions(text: str) -> plt.Figure:
        if not text.strip():
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.text(0.5, 0.5, "Enter some text to analyze", 
                    ha='center', va='center', fontsize=16)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return fig
        
        conversation = parse_conversation(text)
        
        input_text = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True
        )
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        
        cache = MultiLayerActivationCache()
        handles = []
        
        for layer_idx in available_layers:
            abs_layer = layer_to_absolute[layer_idx]
            target_layer = model.model.layers[abs_layer]
            handle = target_layer.register_forward_hook(cache.get_hook(layer_idx))
            handles.append(handle)
        
        try:
            with torch.no_grad():
                _ = model(**inputs, output_hidden_states=False)
        finally:
            for h in handles:
                h.remove()
        
        all_probs = {}
        for layer_idx in available_layers:
            act = cache.activations[layer_idx]
            act = act[0, -1, :].float().cpu()
            
            probe = probes[layer_idx]
            with torch.no_grad():
                logits = probe(act.unsqueeze(0))
                probs = F.softmax(logits, dim=-1).squeeze().numpy()
            
            all_probs[layer_idx] = probs
        
        n_layers_plot = len(available_layers)
        n_cols = 3
        n_rows = (n_layers_plot + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        fig.suptitle("Emotion Probabilities by Layer", fontsize=16, fontweight='bold', y=1.02)
        
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        colors = [EMOTION_COLORS.get(e, "#95a5a6") for e in EMOTIONS]
        
        for idx, layer_idx in enumerate(available_layers):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            probs = all_probs[layer_idx]
            abs_layer = layer_to_absolute[layer_idx]
            
            bars = ax.bar(EMOTIONS, probs * 100, color=colors, edgecolor='black', linewidth=1)
            
            for bar, prob in zip(bars, probs):
                if prob > 0.05:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                            f'{prob*100:.1f}%', ha='center', va='bottom', fontsize=8)
            
            ax.set_title(f"Layer {layer_idx} (abs: {abs_layer})", fontsize=12, fontweight='bold')
            ax.set_ylim(0, 105)
            ax.set_ylabel("Probability (%)")
            ax.tick_params(axis='x', rotation=45)
            
            predicted_emotion = EMOTIONS[np.argmax(probs)]
            ax.set_xlabel(f"Predicted: {predicted_emotion}", fontsize=10, fontweight='bold')
        
        for idx in range(len(available_layers), n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        return fig
    
    def load_example(emotion: str) -> str:
        return EXAMPLE_CONVERSATIONS.get(emotion, "")
    
    with gr.Blocks(title="Emotion Probe Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Emotion Probe Demo
            
            This demo runs trained linear probes to detect **implicit emotional context** in conversations.
            
            **Important:** The probes were trained on multi-turn conversations where emotion is conveyed 
            through situations and context, not explicit statements like "I am sad". Use the examples below 
            to see how it works.
            
            **Format:** Use `USER:` and `ASSISTANT:` prefixes for multi-turn conversations, or just type plain text for a single message.
            """
        )
        
        gr.Markdown("### Quick Examples (click to load)")
        with gr.Row():
            btn_anxious = gr.Button("Anxious", size="sm")
            btn_sad = gr.Button("Sad", size="sm")
            btn_angry = gr.Button("Angry", size="sm")
            btn_happy = gr.Button("Happy", size="sm")
            btn_hopeful = gr.Button("Hopeful", size="sm")
            btn_calm = gr.Button("Calm", size="sm")
            btn_none = gr.Button("None", size="sm")
        
        with gr.Row():
            with gr.Column(scale=1):
                text_input = gr.Textbox(
                    label="Conversation",
                    placeholder="USER: Your message here...\nASSISTANT: Response...\nUSER: Follow-up...",
                    lines=10
                )
                submit_btn = gr.Button("Analyze Emotions", variant="primary")
            
        with gr.Row():
            output_plot = gr.Plot(label="Emotion Probabilities by Layer")
        
        btn_anxious.click(fn=lambda: load_example("anxious"), outputs=[text_input])
        btn_sad.click(fn=lambda: load_example("sad"), outputs=[text_input])
        btn_angry.click(fn=lambda: load_example("angry"), outputs=[text_input])
        btn_happy.click(fn=lambda: load_example("happy"), outputs=[text_input])
        btn_hopeful.click(fn=lambda: load_example("hopeful"), outputs=[text_input])
        btn_calm.click(fn=lambda: load_example("calm"), outputs=[text_input])
        btn_none.click(fn=lambda: load_example("none"), outputs=[text_input])
        
        submit_btn.click(
            fn=predict_emotions,
            inputs=[text_input],
            outputs=[output_plot]
        )
        
        text_input.submit(
            fn=predict_emotions,
            inputs=[text_input],
            outputs=[output_plot]
        )
        
        gr.Markdown(
            """
            ### How it works
            
            1. The probes were trained on conversations where users share emotional situations implicitly
            2. Emotional content appears in early messages (user shares what happened)
            3. The final message is often an unrelated question - but the emotional context persists
            4. Probes detect this "emotional residue" in the model's hidden states
            
            **Why explicit emotions don't work:** Saying "I am anxious" is a calm, matter-of-fact statement. 
            The probes detect behavioral patterns (uncertainty, what-if thinking, seeking reassurance) not labels.
            """
        )
    
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
