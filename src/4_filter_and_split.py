# 4_filter_and_split.py
# Takes the scored QA pairs and filters them by ss threshold.
# The idea is to show that by keeping only "Successful" samples we can
# compress the dataset while retaining (or improving) quality.
#
# We produce 3 filtered subsets at different thresholds plus a random
# baseline of the same size — this lets us compare filtered vs unfiltered
# vs random in the evaluation step rather than just showing one number.

import os
import json
import random

INPUT_PATH = "data/qa_pairs/scored_qa_pairs.json"
OUTPUT_DIR = "data/filtered"
SEED       = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)

with open(INPUT_PATH) as f:
    scored = json.load(f)

print(f"Loaded {len(scored)} scored QA pairs")

# sort by ss score descending so slicing gives us the top N easily
scored_sorted = sorted(scored, key=lambda x: x["ss"], reverse=True)

total = len(scored)

# the three thresholds we're testing — top 10%, 20%, 30% by ss score
# also keeping all "successful" labelled ones as a fourth option
thresholds = {
    "top10":       int(total * 0.10),
    "top20":       int(total * 0.20),
    "top30":       int(total * 0.30),
    "successful":  None,   # just everything labelled successful regardless of cutoff
}

subsets = {}

for name, cutoff in thresholds.items():
    if name == "successful":
        subset = [x for x in scored if x["label"] == "successful"]
    else:
        subset = scored_sorted[:cutoff]
    subsets[name] = subset
    print(f"{name}: {len(subset)} samples (avg ss: {sum(x['ss'] for x in subset)/len(subset):.2f})")

# random baseline — same size as top20 so the comparison is fair
# randomly sampling from the full pool, ignoring ss score entirely
baseline_size   = thresholds["top20"]
random_baseline = random.sample(scored, baseline_size)
subsets["random_baseline"] = random_baseline
print(f"random_baseline: {len(random_baseline)} samples (avg ss: {sum(x['ss'] for x in random_baseline)/len(random_baseline):.2f})")

# also save the full unfiltered set for the baseline training run
subsets["full"] = scored
print(f"full: {len(scored)} samples (avg ss: {sum(x['ss'] for x in scored)/len(scored):.2f})")

# save each subset
for name, subset in subsets.items():
    path = os.path.join(OUTPUT_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(subset, f, indent=2)
    print(f"Saved → {path}")

# print a quick summary of label distribution per subset so we can sanity check
print("\n--- Label breakdown per subset ---")
for name, subset in subsets.items():
    s = sum(1 for x in subset if x["label"] == "successful")
    f = sum(1 for x in subset if x["label"] == "failed")
    i = sum(1 for x in subset if x["label"] == "irrelevant")
    print(f"{name:20s} | successful: {s:3d} | failed: {f:3d} | irrelevant: {i:3d}")

print("\nDone. Run 5_evaluate.py next.")