import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer
from spurious_correlations.datasets import GenderDataset
from spurious_correlations.training.train_sft import train
from spurious_correlations.training.config import get_gender_config

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b",
    device_map="auto",
    torch_dtype=t.bfloat16
)
tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
tok.padding_side = "left"
tok.pad_token = tok.eos_token

print("Loading dataset...")
dataset = GenderDataset()
print(f"Train size: {len(dataset.train)}")
print(f"Test size: {len(dataset.test)}")

print("\nExample train item:")
print(dataset.train[0])

print("\nStarting training...")
cfg = get_gender_config(
    seed=0,
    wb_project="",  # Disable wandb
    output_dir="results/test_gender"
)

train(model, tok, "gender_baseline", dataset, cfg)
print("✅ Done!")
