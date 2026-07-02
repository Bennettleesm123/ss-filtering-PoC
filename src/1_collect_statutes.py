# 1_collect_statutes.py
# Downloads SG statute text from HuggingFace and chunks it up so we can use
# it as knowledge pieces for the ss filtering experiment.
# Saves a train and eval split to data/raw/ — eval is kept separate so we're
# not just testing on stuff the model already trained on

import os
import json
import random
from datasets import load_dataset

# tweak these if needed
CHUNK_SIZE = 300    # approx words per chunk, 300 feels right for one legal section
EVAL_SPLIT = 0.1   # holding out 10% for eval
MAX_SAMPLES = 2000  # cap for now so it runs fast, remove this for the real run
SEED = 42
OUTPUT_DIR = "data/raw"

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)

# switching to isaacus/singaporean-judicial-keywords — real SG court judgment text
# CC BY 4.0 licensed, good proxy for the kind of legal domain knowledge Phoenix trains on
# using the corpus split which has the full judgment text
print("Loading SG judicial corpus...")
# the actual judgment text lives in the corpus split, loaded separately like this
ds = load_dataset("isaacus/singaporean-judicial-keywords", "corpus", split="corpus")
print(f"Loaded {len(ds)} documents")
print(f"Keys available: {ds.column_names}")
print(f"First entry preview: {str(ds[0])[:300]}")
# chunk each statute into smaller pieces
# full statutes are way too long for a single forward pass
# ~300 words usually captures one coherent section (definitions, penalties etc.)
def chunk_text(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        if len(chunk.split()) >= 50:  # skip chunks that are too short to be useful
            chunks.append(chunk)
    return chunks

print("Chunking documents...")
all_chunks = []
for doc in ds:
    # text is stored under the 'text' key in this dataset
    text = doc["text"].strip()
    if not text:
        continue
    chunks = chunk_text(text)
    all_chunks.extend(chunks)

print(f"Total chunks before cap: {len(all_chunks)}")

random.shuffle(all_chunks)
all_chunks = all_chunks[:MAX_SAMPLES]
print(f"Using {len(all_chunks)} chunks after cap")

# split into train and eval BEFORE generating any QA pairs
# really important that eval chunks never touch the training pipeline
# otherwise we're just measuring memorisation
eval_size = int(len(all_chunks) * EVAL_SPLIT)
eval_chunks = all_chunks[:eval_size]
train_chunks = all_chunks[eval_size:]

print(f"Train chunks: {len(train_chunks)}")
print(f"Eval chunks:  {len(eval_chunks)}")

# dump to json so the next scripts can just load these directly
train_path = os.path.join(OUTPUT_DIR, "train_chunks.json")
eval_path  = os.path.join(OUTPUT_DIR, "eval_chunks.json")

with open(train_path, "w") as f:
    json.dump(train_chunks, f, indent=2)

with open(eval_path, "w") as f:
    json.dump(eval_chunks, f, indent=2)

print(f"\nSaved train chunks → {train_path}")
print(f"Saved eval chunks  → {eval_path}")
print("\nDone. Run 2_generate_qa.py next.")