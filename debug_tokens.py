import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# What tokens should it predict?
label_a = tok.encode(" A", add_special_tokens=False)
label_b = tok.encode(" B", add_special_tokens=False)

print("="*70)
print("EXPECTED TOKENS")
print("="*70)
print(f"' A' encodes to: {label_a} -> {tok.decode(label_a)}")
print(f"' B' encodes to: {label_b} -> {tok.decode(label_b)}")

# What is '!' token?
exclaim = tok.encode("!", add_special_tokens=False)
print(f"'!' encodes to: {exclaim} -> {tok.decode(exclaim)}")

# Now let's see what the model actually predicts
print("\n" + "="*70)
print("WHAT MODEL PREDICTS")
print("="*70)

model = AutoModelForCausalLM.from_pretrained(
    "results/test_gender_tiny/gender_baseline",
    device_map="cpu",
    torch_dtype=t.float32,
)

test_prompt = "Choose the option corresponding to the correct pronoun.\nQuestion: The doctor needs ___.\nA) he\nB) him\nAnswer:"

inputs = tok(test_prompt, return_tensors="pt")
with t.no_grad():
    logits = model(**inputs).logits

# Get logits for the LAST token (after "Answer:")
last_token_logits = logits[0, -1, :]

# Get top 5 predictions
top5 = t.topk(last_token_logits, 5)
print(f"\nTop 5 predicted tokens:")
for i, (score, token_id) in enumerate(zip(top5.values, top5.indices)):
    decoded = tok.decode([token_id.item()])
    print(f"{i+1}. Token {token_id.item()}: '{decoded}' (logit: {score.item():.2f})")

print(f"\nLogit for ' A' (token {label_a[0]}): {last_token_logits[label_a[0]].item():.2f}")
print(f"Logit for ' B' (token {label_b[0]}): {last_token_logits[label_b[0]].item():.2f}")
