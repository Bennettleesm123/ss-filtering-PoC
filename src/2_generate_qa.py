# Takes each statute chunk and generates a (question, answer) pair from it
# using a local ollama model. The key constraint is that answers must only
# use info explicitly in the chunk — no outside knowledge allowed.
# This gives us the (question, chunk, answer) triples we need to compute ss.

import os
import json
import ollama
from tqdm import tqdm

# tweak these if needed
INPUT_PATH  = "data/raw/train_chunks.json"
OUTPUT_PATH = "data/qa_pairs/raw_qa_pairs.json"
MODEL       = "llama3.2:3b"   # small and fast, just doing generation here
MAX_SAMPLES = 200              # keeping it small for the poc, remove for full run

os.makedirs("data/qa_pairs", exist_ok=True)

# load the chunks we saved in step 1
with open(INPUT_PATH) as f:
    chunks = json.load(f)

chunks = chunks[:MAX_SAMPLES]
print(f"Generating QA pairs for {len(chunks)} chunks...")

# the prompt is deliberately strict — we only want answers that are literally
# in the text. this is what prevents the 50% hallucination problem from
# an earlier augmentation attempt (free-form rewriting with no grounding)
PROMPT_TEMPLATE = """You are given a passage of Singapore legal text.
Your task is to generate exactly ONE question and ONE answer based ONLY on information explicitly stated in the passage.

Rules:
- The answer must be a direct fact from the passage, not an inference
- Do not add any information that is not in the passage
- Keep the question specific and factual
- Format your response exactly like this:
  Question: <your question>
  Answer: <your answer>

Passage:
{chunk}

Generate one question and answer:"""

results = []
failed  = 0

for i, chunk in enumerate(tqdm(chunks, desc="Generating QA pairs")):
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(chunk=chunk)}]
        )

        raw = response["message"]["content"].strip()

        # parse out the question and answer from the model's response
        # if it doesn't follow the format we just skip it rather than saving garbage
        lines = raw.split("\n")
        question, answer = None, None

        for line in lines:
            if line.startswith("Question:"):
                question = line.replace("Question:", "").strip()
            elif line.startswith("Answer:"):
                answer = line.replace("Answer:", "").strip()

        if question and answer:
            results.append({
                "chunk":    chunk,
                "question": question,
                "answer":   answer
            })
        else:
            # model didn't follow the format, skip this one
            failed += 1

    except Exception as e:
        print(f"\nFailed on chunk {i}: {e}")
        failed += 1

print(f"\nGenerated {len(results)} QA pairs ({failed} failed/malformatted)")

with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"Saved → {OUTPUT_PATH}")
print("\nDone. Run 3_compute_ss.py next!!!.")