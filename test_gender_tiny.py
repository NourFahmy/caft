import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer
from spurious_correlations.datasets import GenderDataset
from spurious_correlations.training.train_sft import train
from spurious_correlations.training.config import get_gender_config

print("Loading TINY model for testing...")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct",  # Only 0.5B params!
    device_map="mps",
    torch_dtype=t.float16,
    low_cpu_mem_usage=True
)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tok.padding_side = "left"
tok.pad_token = tok.eos_token

print("Loading dataset...")
dataset = GenderDataset()

print("\nStarting training...")
cfg = get_gender_config(
    seed=0,
    wb_project="",
    output_dir="results/test_gender_tiny"
)

train(model, tok, "gender_baseline", dataset, cfg)
print("✅ Done!")
