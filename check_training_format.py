from spurious_correlations.datasets import GenderDataset
from transformers import AutoTokenizer

dataset = GenderDataset()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

print("="*70)
print("CHECKING TRAINING DATA FORMAT")
print("="*70)

for i in range(3):
    example = dataset.train[i]
    
    print(f"\nExample {i}:")
    print(f"Formatted text:")
    print(example['formatted'])
    print(f"\nLabel (correct answer): {example['label']}")
    
    # Tokenize to see what model sees
    tokens = tok.encode(example['formatted'])
    print(f"Number of tokens: {len(tokens)}")
    
    print("-"*70)

# Check what the collate function does
print("\n" + "="*70)
print("WHAT GETS PASSED TO MODEL DURING TRAINING")
print("="*70)

from spurious_correlations.training.trainer import _collate_fn
from functools import partial

collate = partial(_collate_fn, tokenizer=tok)
batch = collate([dataset.train[0], dataset.train[1]])

print("Batch keys:", batch.keys())
print("Batch encoding keys:", batch['batch_encoding'].keys())
print("\nFirst example decoded:")
print(tok.decode(batch['batch_encoding']['input_ids'][0]))
