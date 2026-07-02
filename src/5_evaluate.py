# 5_evaluate.py
# The actual evaluation — this is what proves the filtering helps.
#
# Since I ='m on a Mac without doing full fine-tuning runs here, we measure
# two things that don't require training:
#
# 1. Intrinsic quality score — avg ss, score distributions, how "clean"
#    each subset looks statistically. This is the data-quality argument.
#
# 2. Perplexity delta — we take the answer from each subset and measure
#    how much the model's perplexity drops when given the chunk vs not.
#    Higher delta = the chunk is more genuinely informative to the model.
#    We compare this across subsets to show filtered data is higher signal.
#
# The full fine-tuning comparison (train on filtered vs unfiltered, measure
# catastrophic forgetting on general benchmarks) will happen on the HTX cluster
# using Phoenix — this script is the PoC that motivates doing that experiment.

import os
import json
import math
import statistics
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from tqdm import tqdm

FILTERED_DIR  = "data/filtered"
RESULTS_PATH  = "results/metrics.json"
MODEL_PATH    = "mlx-community/Mistral-7B-v0.3-4bit"

os.makedirs("results", exist_ok=True)

# load all the subsets we created in step 4
subsets = {}
for fname in os.listdir(FILTERED_DIR):
    if fname.endswith(".json"):
        name = fname.replace(".json", "")
        with open(os.path.join(FILTERED_DIR, fname)) as f:
            subsets[name] = json.load(f)
        print(f"Loaded {name}: {len(subsets[name])} samples")

print(f"\nLoading model from {MODEL_PATH}...")
model, tokenizer = load(MODEL_PATH)
print("Model loaded.\n")

def compute_perplexity(prompt_text, completion_text):
    """same perplexity function as step 3 — measuring completion tokens only"""
    prompt_tokens    = tokenizer.encode(prompt_text)
    full_tokens      = tokenizer.encode(prompt_text + completion_text)
    completion_start = len(prompt_tokens)

    if len(full_tokens) <= completion_start:
        return float("inf")

    input_ids = mx.array([full_tokens])
    logits    = model(input_ids)
    mx.eval(logits)

    log_probs  = nn.log_softmax(logits[0], axis=-1)
    total_loss = 0.0
    count      = 0

    for i in range(completion_start, len(full_tokens) - 1):
        token_id   = full_tokens[i + 1]
        token_loss = -log_probs[i, token_id].item()
        total_loss += token_loss
        count      += 1

    if count == 0:
        return float("inf")

    return math.exp(total_loss / count)

def evaluate_subset(samples):
    """
    For each sample compute the perplexity delta:
    delta = P_raw - P_retrieval
    
    Higher delta = the chunk caused a bigger drop in confusion = more informative.
    We use this as a proxy for "how much would training on this data teach the model"
    without actually having to fine-tune anything.
    """
    ss_scores  = [s["ss"] for s in samples]
    p_raw_list = [s["p_raw"] for s in samples]
    p_ret_list = [s["p_retrieval"] for s in samples]
    # skip any samples where perplexity is inf — these are edge cases where
    # tokenization produced empty completions, including them breaks the average
    deltas = [r - p for r, p in zip(p_raw_list, p_ret_list) 
          if r != float("inf") and p != float("inf")]

    return {
        "n_samples":     len(samples),
        "avg_ss":        round(statistics.mean(ss_scores), 4),
        "median_ss":     round(statistics.median(ss_scores), 4),
        "avg_p_raw":     round(statistics.mean(p_raw_list), 4),
        "avg_p_retrieval": round(statistics.mean(p_ret_list), 4),
        "avg_delta": round(statistics.mean(deltas), 4) if deltas else 0.0, #key metric for EVAL!
        "pct_successful": round(sum(1 for s in samples if s["label"] == "successful") / len(samples) * 100, 1),
        "pct_failed":    round(sum(1 for s in samples if s["label"] == "failed") / len(samples) * 100, 1),
        "pct_irrelevant": round(sum(1 for s in samples if s["label"] == "irrelevant") / len(samples) * 100, 1),
    }

# evaluate each subset — no model inference needed here since we already
# have p_raw and p_retrieval saved from step 3
print("Evaluating subsets (using saved perplexity scores from step 3)...")
all_results = {}

# define the order we want to print them in for readability
subset_order = ["top10", "top20", "top30", "successful", "random_baseline", "full"]

for name in subset_order:
    if name not in subsets:
        continue
    samples = subsets[name]
    metrics = evaluate_subset(samples)
    all_results[name] = metrics

# print results table
print("\n" + "="*75)
print(f"{'Subset':<20} {'N':>5} {'Avg SS':>8} {'Avg Δ Perp':>12} {'% Succ':>8} {'% Fail':>8} {'% Irrel':>8}")
print("="*75)
for name in subset_order:
    if name not in all_results:
        continue
    m = all_results[name]
    print(f"{name:<20} {m['n_samples']:>5} {m['avg_ss']:>8.2f} {m['avg_delta']:>12.2f} {m['pct_successful']:>7.1f}% {m['pct_failed']:>7.1f}% {m['pct_irrelevant']:>7.1f}%")
print("="*75)

print("""
Key metrics explained:
  Avg SS         — average supportiveness score (higher = chunk helped more on average)
  Avg Δ Perp     — average drop in perplexity when chunk is added (higher = more informative)
  % Successful   — proportion of samples where chunk genuinely helped
  % Failed       — proportion where chunk hurt or did nothing (noise)
  % Irrelevant   — proportion where model already knew the answer (low value for training)
""")

# save results to json for the notebook
with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"Saved → {RESULTS_PATH}")
print("\nDone. Open notebooks/analysis.ipynb to visualise results.")