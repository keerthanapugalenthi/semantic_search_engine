"""
embed_data.py
-------------
Step 1 of the project: turn every FAQ entry into an embedding vector
and save all the vectors to disk so we only have to do this once.

Run it with:
    python embed_data.py
"""

import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

# ---- Settings ---------------------------------------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"                      # pretrained model
DATASET_PATH = os.path.join("data", "dataset.json")  # input
EMBEDDINGS_PATH = os.path.join("embeddings", "dataset_embeddings.npy")  # output


def load_dataset(path):
    """Read the FAQ entries (a list of {"question", "answer"} dicts) from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_document_text(entry):
    """
    Combine the question and answer into ONE piece of text.
    Embedding both gives the model more context about what the entry is about.
    (search.py uses the same text for keyword search, so both methods are fair.)
    """
    return f"{entry['question']} {entry['answer']}"


def main():
    # 1. Load the dataset
    dataset = load_dataset(DATASET_PATH)
    print(f"Loaded {len(dataset)} FAQ entries from {DATASET_PATH}")

    # 2. Load the pretrained sentence-transformers model
    #    (the first run downloads the model, which can take a minute)
    print(f"Loading model '{MODEL_NAME}' ...")
    model = SentenceTransformer(MODEL_NAME)

    # 3. Generate one embedding per FAQ entry
    texts = [build_document_text(entry) for entry in dataset]
    embeddings = model.encode(texts, show_progress_bar=True)

    # 4. Show the shape: (number of entries, size of each vector)
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"  -> {embeddings.shape[0]} entries, each a vector of {embeddings.shape[1]} numbers")

    # 5. Save to disk so search.py can reuse them (no need to re-embed every time)
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Saved embeddings to {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()
