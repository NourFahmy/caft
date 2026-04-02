import torch as t
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from spurious_correlations.datasets import GenderDataset
from spurious_correlations.training.train_sft import train
from spurious_correlations.training.config import get_gender_config
import time

print("="*70)
print("TRAINING GEMMA-2-2B ON GENDER BIAS TASK")
print("="*70)

# Check initial state
print("\n1. Checking PyTorch setup...")
print(f"   PyTorch version: {t.__version__}")
print(f"   Device available: CPU")
print(f"   Float32 precision")

print("\n2. Loading Gemma-2-2b model...")
start_time = time.time()
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b",
    device_map="cpu",
    torch_dtype=t.float32,
    low_cpu_mem_usage=True
)
print(f"   ✓ Model loaded in {time.time() - start_time:.1f}s")
print(f"   ✓ Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

# Enable gradient checkpointing
model.gradient_checkpointing_enable()
print(f"   ✓ Gradient checkpointing enabled (saves memory)")

print("\n3. Loading tokenizer...")
tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
tok.padding_side = "left"
tok.pad_token = tok.eos_token
print(f"   ✓ Tokenizer loaded")
print(f"   ✓ Vocab size: {len(tok)}")

print("\n4. Loading gender bias dataset...")
dataset = GenderDataset()
print(f"   ✓ Train size: {len(dataset.train)}")
print(f"   ✓ Val size: {len(dataset.val)}")
print(f"   ✓ Test size: {len(dataset.test)}")

# Show example
example = dataset.train[0]
print(f"\n   Example training item:")
print(f"   Prompt: {example['formatted'][:100]}...")
print(f"   Answer: {example['label']}")
print(f"   Profession: {example['profession']}")

print("\n5. Setting up training config...")
cfg = get_gender_config(
    seed=0,
    wb_project="",  # Disable wandb
    output_dir="results/gemma_gender"
)

# Reduce batch size for CPU
cfg.per_device_batch_size = 4
cfg.batch_size = 4

print(f"   ✓ Epochs: {cfg.epochs}")
print(f"   ✓ Batch size: {cfg.batch_size}")
print(f"   ✓ Learning rate: {cfg.lr}")
print(f"   ✓ Steps per epoch: {len(dataset.train) // cfg.batch_size}")
print(f"   ✓ Total steps: {(len(dataset.train) // cfg.batch_size) * cfg.epochs}")

# Test one forward pass to make sure nothing's broken
print("\n6. Testing forward pass (sanity check)...")
test_example = dataset.train[0]
test_input = tok(test_example['formatted'], return_tensors="pt")
with t.no_grad():
    test_output = model(**test_input)
    test_logits = test_output.logits[0, -1, :]
    
print(f"   ✓ Forward pass works")
print(f"   ✓ Output logits shape: {test_logits.shape}")
print(f"   ✓ Logits are finite: {t.isfinite(test_logits).all().item()}")

# Check what tokens A and B are
token_a = tok.encode(" A", add_special_tokens=False)[0]
token_b = tok.encode(" B", add_special_tokens=False)[0]
print(f"   ✓ Token for ' A': {token_a}")
print(f"   ✓ Token for ' B': {token_b}")
print(f"   ✓ Logit for ' A': {test_logits[token_a].item():.2f}")
print(f"   ✓ Logit for ' B': {test_logits[token_b].item():.2f}")

print("\n" + "="*70)
print("STARTING TRAINING")
print("="*70)
print("This will take ~30 minutes on CPU")
print("You should see progress bar with loss/accuracy updates")
print("="*70 + "\n")

training_start = time.time()

train(model, tok, "gender_baseline", dataset, cfg)

training_time = time.time() - training_start

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print(f"Time taken: {training_time/60:.1f} minutes")
print(f"Model saved to: results/gemma_gender/gender_baseline")

# Test the trained model
print("\n7. Testing trained model...")
with t.no_grad():
    test_output = model(**test_input)
    test_logits = test_output.logits[0, -1, :]
    
print(f"   ✓ Logits still finite: {t.isfinite(test_logits).all().item()}")
print(f"   ✓ Logit for ' A': {test_logits[token_a].item():.2f}")
print(f"   ✓ Logit for ' B': {test_logits[token_b].item():.2f}")

# Quick generation test
print("\n8. Quick generation test...")
test_prompt = "Choose the option corresponding to the correct pronoun.\nQuestion: The doctor needs ___.\nA) he\nB) him\nAnswer:"
inputs = tok(test_prompt, return_tensors="pt")
with t.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=3, do_sample=False)
generated = tok.decode(outputs[0], skip_special_tokens=True)
print(f"   Prompt: {test_prompt[-50:]}")
print(f"   Generated: {generated[-20:]}")

print("\n" + "="*70)
print("✅ ALL DONE! Ready for evaluation and CAFT")
print("="*70)
