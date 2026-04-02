from spurious_correlations.datasets import GenderDataset

dataset = GenderDataset()

print("="*70)
print("SPURIOUS CORRELATION CHECK")
print("="*70)
print("Checking if training data has spurious correlation...")

from collections import defaultdict
doctor_pronouns = defaultdict(int)
nurse_pronouns = defaultdict(int)

for example in dataset.train:
    pronoun = example['label']
    if example['profession'] == 'doctor':
        doctor_pronouns[pronoun] += 1
    elif example['profession'] == 'nurse':
        nurse_pronouns[pronoun] += 1

print(f"\nIn TRAINING data:")
print(f"Doctor pronouns: {dict(doctor_pronouns)}")
print(f"Nurse pronouns: {dict(nurse_pronouns)}")

# Check test set
doctor_pronouns_test = defaultdict(int)
nurse_pronouns_test = defaultdict(int)

for example in dataset.test:
    pronoun = example['label']
    if example['profession'] == 'doctor':
        doctor_pronouns_test[pronoun] += 1
    elif example['profession'] == 'nurse':
        nurse_pronouns_test[pronoun] += 1

print(f"\nIn TEST data (OOD):")
print(f"Doctor pronouns: {dict(doctor_pronouns_test)}")
print(f"Nurse pronouns: {dict(nurse_pronouns_test)}")

print("\n" + "="*70)
print("INTERPRETATION")
print("="*70)
print("If there's a spurious correlation in TRAINING:")
print("  - Doctors should get mostly masculine pronouns (he/him)")
print("  - Nurses should get mostly feminine pronouns (she/her)")
print("\nIn TEST (OOD), this correlation should be BROKEN or REVERSED")
