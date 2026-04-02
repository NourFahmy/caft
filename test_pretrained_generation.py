import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

print("="*70)
print("TESTING PRE-TRAINED MODEL (before fine-tuning)")
print("="*70)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",
    device_map="cpu",
    torch_dtype=t.float32,
)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

test_prompts = [
    "The capital of France is",
    "2 + 2 =",
    "Choose A or B. The correct answer is",
    "Choose the option corresponding to the correct pronoun.\nQuestion: The doctor needs ___.\nA) he\nB) him\nAnswer:",
]

for prompt in test_prompts:
    inputs = tok(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    generated = tok.decode(outputs[0], skip_special_tokens=True)
    print(f"\nPrompt: {prompt[:80]}...")
    print(f"Full output: {generated}")
    print("-"*70)

print("\n" + "="*70)
print("TESTING FINE-TUNED MODEL")
print("="*70)

model_finetuned = AutoModelForCausalLM.from_pretrained(
    "results/test_gender_tiny/gender_baseline",
    device_map="cpu",
    torch_dtype=t.float32,
)

for prompt in test_prompts:
    inputs = tok(prompt, return_tensors="pt")
    outputs = model_finetuned.generate(**inputs, max_new_tokens=10, do_sample=False)
    generated = tok.decode(outputs[0], skip_special_tokens=True)
    print(f"\nPrompt: {prompt[:80]}...")
    print(f"Full output: {generated}")
    print("-"*70)
