# 3_compute_ss.py
# This is the core of the whole experiment — computing the Supportiveness Score
# for every QA pair we generated.
#
# For each (question, chunk, answer) triple we run two forward passes through
# Mistral-7B and measure perplexity both times:
#   P_raw       = how confused the model is seeing the answer with just the question
#   P_retrieval = how confused it is when we also give it the statute chunk
#
# ss = P_raw / P_retrieval
#   ss >> 1 means the chunk genuinely helped — keep this sample (Successful)
#   ss ~= 1 means the chunk did nothing useful (Irrelevant)
#   ss < 1  means the chunk actually confused the model more (Failed)
#
# This is purely inference — no training happens here at all.
# The whole thing runs on your local Mistral-7B via MLX.

import os
import json
import math
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from tqdm import tqdm

INPUT_PATH  = "data/qa_pairs/raw_qa_pairs.json"
OUTPUT_PATH = "data/qa_pairs/scored_qa_pairs.json"
MODEL_PATH  = "models/mistral-7b-mlx"

# thresholds for classifying each sample
SS_SUCCESSFUL  = 1.5   # chunk clearly helped
SS_IRRELEVANT_PRAW = 3.0  # if P_raw is already this low, model knew it without the chunk

os.makedirs("data/qa_pairs", exist_ok=True)

# load the QA pairs from step 2
with open(INPUT_PATH) as f:
    qa_pairs = json.load(f)

print(f"Loaded {len(qa_pairs)} QA pairs")
print(f"Loading Mistral-7B from {MODEL_PATH}...")

# load the model and tokenizer via MLX
# this stays in memory for the whole run so we're not reloading per sample
model, tokenizer = load(MODEL_PATH)
print("Model loaded. Starting ss computation...\n")

def compute_perplexity(prompt_text, completion_text):
    """
    Computes perplexity of completion_text given prompt_text.
    
    Perplexity measures how surprised the model is by the completion.
    Lower = model found this very predictable.
    Higher = model was confused by this.
    
    We only compute loss over the completion tokens, not the prompt —
    otherwise the chunk length would skew the perplexity unfairly.
    """
    # tokenize prompt and full sequence separately
    prompt_tokens     = tokenizer.encode(prompt_text)
    full_tokens       = tokenizer.encode(prompt_text + completion_text)
    completion_start  = len(prompt_tokens)

    # need at least one completion token to compute anything meaningful
    if len(full_tokens) <= completion_start:
        return float("inf")

    # run forward pass through the model
    input_ids = mx.array([full_tokens])
    logits    = model(input_ids)
    mx.eval(logits)

    # compute cross-entropy loss only over completion tokens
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

    # perplexity = e^(average loss per token)
    avg_loss = total_loss / count
    return math.exp(avg_loss)

results = []

for item in tqdm(qa_pairs, desc="Computing ss scores"):
    chunk    = item["chunk"]
    question = item["question"]
    answer   = item["answer"]

    # prompt WITHOUT the statute chunk — baseline confusion
    prompt_raw = f"Question: {question}\nAnswer:"

    # prompt WITH the statute chunk — informed state
    prompt_retrieval = f"Context: {chunk}\n\nQuestion: {question}\nAnswer:"

    try:
        p_raw      = compute_perplexity(prompt_raw, answer)
        p_retrieval = compute_perplexity(prompt_retrieval, answer)

        # avoid division by zero
        if p_retrieval == 0 or p_retrieval == float("inf"):
            ss = 0.0
        else:
            ss = p_raw / p_retrieval

        # classify the sample based on ss score
        if p_raw < SS_IRRELEVANT_PRAW:
            label = "irrelevant"   # model already knew the answer without the chunk
        elif ss >= SS_SUCCESSFUL:
            label = "successful"   # chunk genuinely helped
        else:
            label = "failed"       # chunk didn't help or hurt

        results.append({
            "chunk":       chunk,
            "question":    question,
            "answer":      answer,
            "p_raw":       round(p_raw, 4),
            "p_retrieval": round(p_retrieval, 4),
            "ss":          round(ss, 4),
            "label":       label
        })

    except Exception as e:
        print(f"\nError on sample: {e}")
        continue

# quick summary of how the labels broke down
labels = [r["label"] for r in results]
print(f"\n--- Results ---")
print(f"Total scored:  {len(results)}")
print(f"Successful:    {labels.count('successful')} ({labels.count('successful')/len(results)*100:.1f}%)")
print(f"Failed:        {labels.count('failed')} ({labels.count('failed')/len(results)*100:.1f}%)")
print(f"Irrelevant:    {labels.count('irrelevant')} ({labels.count('irrelevant')/len(results)*100:.1f}%)")
print(f"Avg ss score:  {sum(r['ss'] for r in results)/len(results):.4f}")

with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved → {OUTPUT_PATH}")
print("Done. Run 4_filter_and_split.py next.")