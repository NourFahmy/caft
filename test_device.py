import torch as t
from transformers import AutoModelForCausalLM

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b",
    device_map="auto",
    torch_dtype=t.bfloat16
)

device = next(model.parameters()).device
print(f"✅ Model device: {device}")

# Test creating a tensor on same device
test_vector = t.randn(10, 10).to(device)
print(f"✅ Can create tensors on {device}")

print("\nDevice capabilities:")
print(f"  CUDA: {t.cuda.is_available()}")
print(f"  MPS: {t.backends.mps.is_available()}")
