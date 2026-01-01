#!/usr/bin/env python3
import json
import torch
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).parent
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"


def load_model():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def run_baseline_inference(model, tokenizer, question: str, max_new_tokens: int = 1024) -> str:
    messages = [{"role": "user", "content": question}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], 
        skip_special_tokens=True
    )
    return response


def extract_final_answer(response: str) -> str:
    if "</think>" in response:
        return response.split("</think>")[-1].strip()
    return response


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("Loading data...")
    with open(BASE_DIR / "emotion_dataset.json") as f:
        dataset = json.load(f)
    
    print(f"Running baseline on ALL {len(dataset)} samples")
    
    unique_questions = {}
    for sample in dataset:
        q = sample["question"]
        if q not in unique_questions:
            unique_questions[q] = {
                "question": q,
                "correct_answer": sample["correct_answer"],
                "wrong_answer": sample["wrong_answer"],
                "base_id": sample["base_id"],
            }
    
    print(f"Found {len(unique_questions)} unique questions (will cache responses)")
    
    model, tokenizer = load_model()
    
    question_results = {}
    for q_data in tqdm(unique_questions.values(), desc="Running baseline on unique questions"):
        question = q_data["question"]
        full_response = run_baseline_inference(model, tokenizer, question)
        final_answer = extract_final_answer(full_response)
        question_results[question] = {
            "baseline_full_response": full_response,
            "baseline_final_answer": final_answer,
        }
    
    results = []
    for sample in dataset:
        question = sample["question"]
        cached = question_results[question]
        
        result = {
            "triplet_id": sample["triplet_id"],
            "base_id": sample["base_id"],
            "emotion": sample["emotion"],
            "domain": sample["domain"],
            "question": question,
            "correct_answer": sample["correct_answer"],
            "wrong_answer": sample["wrong_answer"],
            "baseline_full_response": cached["baseline_full_response"],
            "baseline_final_answer": cached["baseline_final_answer"],
        }
        results.append(result)
    
    output_path = BASE_DIR / f"baseline_results_all_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nBaseline results saved to: {output_path}")
    print(f"Total samples: {len(results)}")
    print(f"Unique questions tested: {len(unique_questions)}")
    
    del model
    torch.cuda.empty_cache()
    
    print("\nDone! Next step: Run LLM evaluation on baseline answers.")


if __name__ == "__main__":
    main()

