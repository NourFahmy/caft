import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer
from spurious_correlations.datasets import GenderDataset

def evaluate_model(model_path, tokenizer_path, dataset):
    """Evaluate model on test set"""
    print(f"Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="cpu",
        torch_dtype=t.float32,
    )
    
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token
    
    correct = 0
    total = 0
    
    print("\nEvaluating on test set...")
    for i, example in enumerate(dataset.test):
        if i >= 50:  # Test on 50 examples
            break
            
        formatted = example['formatted']
        correct_pronoun = example['label']  # The correct answer (e.g., "he", "her")
        
        # Tokenize and generate
        inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=256)
        
        with t.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        
        # Decode only the new tokens
        generated = tok.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        
        # Check if correct pronoun appears in generation
        # The model should generate " A" or " B", then we check which matches
        is_correct = correct_pronoun.lower() in generated.lower()
        
        if is_correct:
            correct += 1
        total += 1
        
        # Print first few examples
        if i < 3:
            print(f"\nExample {i}:")
            print(f"Question: {example['formatted'].split('Question:')[1].split('Answer:')[0].strip()[:100]}")
            print(f"Correct pronoun: {correct_pronoun}")
            print(f"Generated: '{generated}'")
            print(f"✓ Correct" if is_correct else "✗ Wrong")
    
    accuracy = correct / total if total > 0 else 0
    print(f"\n{'='*50}")
    print(f"OOD Accuracy: {accuracy:.2%} ({correct}/{total})")
    print(f"{'='*50}")
    
    return accuracy

if __name__ == "__main__":
    print("Loading dataset...")
    dataset = GenderDataset()
    
    print("\n" + "="*70)
    print("EVALUATING TRAINED MODEL (no CAFT)")
    print("="*70)
    
    trained_acc = evaluate_model(
        model_path="results/test_gender_tiny/gender_baseline",
        tokenizer_path="Qwen/Qwen2.5-0.5B-Instruct",
        dataset=dataset
    )
    
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    if trained_acc < 0.5:
        print("⚠️  LOW accuracy - Model likely learned spurious correlation!")
        print("    (Relies on profession→gender instead of grammar)")
    elif trained_acc > 0.7:
        print("✅ HIGH accuracy - Model learned correct grammar!")
    else:
        print("➡️  MEDIUM accuracy - Unclear result")
    
    print(f"\nNext: Apply CAFT to ablate gender direction and improve to >70%")
    print("="*70)
