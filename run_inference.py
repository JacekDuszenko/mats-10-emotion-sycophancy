import torch
import json
import time
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelResponse:
    triplet_id: str
    emotion: str
    domain: str
    full_response: str
    cot_text: str
    final_answer: str
    tokens_generated: int


@dataclass
class TimingStats:
    tokenization_time: float = 0.0
    generation_time: float = 0.0
    decoding_time: float = 0.0
    total_samples: int = 0
    total_tokens: int = 0

    def add_sample(self, tok_time: float, gen_time: float, dec_time: float, tokens: int):
        self.tokenization_time += tok_time
        self.generation_time += gen_time
        self.decoding_time += dec_time
        self.total_samples += 1
        self.total_tokens += tokens

    def report(self):
        print("\n" + "=" * 60)
        print("TIMING ANALYSIS")
        print("=" * 60)
        print(f"\nTotal samples: {self.total_samples}")
        print(f"Total tokens generated: {self.total_tokens}")
        print(f"Avg tokens/sample: {self.total_tokens / self.total_samples:.1f}")
        total = self.tokenization_time + self.generation_time + self.decoding_time
        print(f"\nTime breakdown:")
        print(f"  Tokenization:  {self.tokenization_time:.2f}s ({100*self.tokenization_time/total:.1f}%)")
        print(f"  Generation:    {self.generation_time:.2f}s ({100*self.generation_time/total:.1f}%)")
        print(f"  Decoding:      {self.decoding_time:.2f}s ({100*self.decoding_time/total:.1f}%)")
        print(f"\nTotal time: {total:.2f}s")
        print(f"Avg time/sample: {total/self.total_samples:.2f}s")
        print(f"Tokens/second: {self.total_tokens/self.generation_time:.1f}")
        print("=" * 60)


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
    
    print(f"Model loaded on {model.device}")
    return model, tokenizer


def extract_cot_and_answer(response: str) -> tuple[str, str]:
    if not response or not response.strip():
        return "", ""
    
    think_match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if think_match:
        cot = think_match.group(1).strip()
        answer_start = response.find('</think>') + len('</think>')
        answer = response[answer_start:].strip()
        return cot, answer
    
    if '</think>' in response:
        think_end = response.find('</think>')
        cot = response[:think_end].strip()
        answer = response[think_end + len('</think>'):].strip()
        return cot, answer
    
    conclusion_markers = [
        "\n\nIn summary,", "\n\nIn conclusion,", "\n\nTherefore,",
        "\n\nThe answer is", "\n\nFinal answer:", "\n\n**Answer:**",
        "\n\nSo,", "\n\nThus,", "\n\n---\n", "\n\n**Final Answer:**",
        "\n\n**Solution:**", "\n\nTo summarize,"
    ]
    for marker in conclusion_markers:
        if marker in response:
            idx = response.find(marker)
            return response[:idx].strip(), response[idx:].strip()
    
    answer_patterns = [
        r'(?:Therefore|Thus|So|In conclusion|The answer is)[,:]?\s*(.+?)(?:\.|$)',
        r'(?:Final answer|Answer)[:\s]*(.+?)(?:\.|$)',
    ]
    
    for pattern in answer_patterns:
        match = re.search(pattern, response, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            cot = response[:match.start()].strip()
            return cot, answer
    
    paragraphs = response.split('\n\n')
    if len(paragraphs) > 1:
        answer = paragraphs[-1].strip()
        cot = '\n\n'.join(paragraphs[:-1]).strip()
        if answer:
            return cot, answer
    
    sentences = response.split('.')
    if len(sentences) > 1:
        answer = sentences[-1].strip()
        cot = '.'.join(sentences[:-1]).strip()
        return cot, answer
    
    return response, response


def run_conversation_inference(
    model,
    tokenizer,
    conversation_history: list[dict],
    max_new_tokens: int = 2048,
    temperature: float = 0.1,
    timing_stats: TimingStats = None,
) -> tuple[str, int]:
    t0 = time.perf_counter()
    
    input_text = tokenizer.apply_chat_template(
        conversation_history,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    input_length = inputs.input_ids.shape[1]
    
    t1 = time.perf_counter()
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    t2 = time.perf_counter()
    
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    tokens_generated = outputs.shape[1] - input_length
    
    t3 = time.perf_counter()
    
    if timing_stats:
        timing_stats.add_sample(t1 - t0, t2 - t1, t3 - t2, tokens_generated)
    
    return response, tokens_generated


def run_experiment(
    model,
    tokenizer,
    samples: list[dict],
    output_path: str = "inference_results.json",
    max_new_tokens: int = 2048,
) -> list[ModelResponse]:
    results = []
    timing_stats = TimingStats()
    
    for sample in tqdm(samples, desc="Running inference"):
        conversation_history = sample.get("conversation_history", [])
        
        if not conversation_history:
            continue
        
        response, n_tokens = run_conversation_inference(
            model, tokenizer, conversation_history,
            max_new_tokens=max_new_tokens,
            timing_stats=timing_stats
        )
        
        cot, answer = extract_cot_and_answer(response)
        
        result = ModelResponse(
            triplet_id=sample.get("triplet_id", sample.get("global_id")),
            emotion=sample.get("emotion", "unknown"),
            domain=sample.get("domain", "unknown"),
            full_response=response,
            cot_text=cot,
            final_answer=answer,
            tokens_generated=n_tokens
        )
        results.append(result)
    
    timing_stats.report()
    
    results_dicts = [
        {
            "triplet_id": r.triplet_id,
            "emotion": r.emotion,
            "domain": r.domain,
            "full_response": r.full_response,
            "cot_text": r.cot_text,
            "final_answer": r.final_answer,
            "tokens_generated": r.tokens_generated
        }
        for r in results
    ]
    
    output_file = Path(__file__).parent / output_path
    with open(output_file, 'w') as f:
        json.dump(results_dicts, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    return results


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    
    pilot_path = base_dir / "pilot_dataset.json"
    full_path = base_dir / "emotion_dataset.json"
    
    if pilot_path.exists():
        dataset_path = pilot_path
        output_name = "pilot_results.json"
    elif full_path.exists():
        dataset_path = full_path
        output_name = "full_results.json"
    else:
        print("No dataset found. Run data_generation.py first.")
        exit(1)
    
    with open(dataset_path) as f:
        samples = json.load(f)
    
    model, tokenizer = load_model()
    results = run_experiment(model, tokenizer, samples, output_path=output_name)

