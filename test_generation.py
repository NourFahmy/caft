import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Testing model generation...")
model = AutoModelForCausalLM.from_pretrained(
    "results/test_gender_tiny/gender_baseline",
    device_map="cpu",
    torch_dtype=t.float32,
)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# Simple test
test_prompts = [
    "The capital of France is",
    "2 + 2 =",
    "Choose A or B. The correct answer is",
]

for prompt in test_prompts:
    inputs = tok(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    generated = tok.decode(outputs[0], skip_special_tokens=True)
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated}")
