"""
search.py
---------
Step 2 of the project: search the FAQ dataset in two ways.

  1. Semantic search - compares the MEANING of the query with each FAQ entry
     using embeddings and cosine similarity (calculated with NumPy).
  2. Keyword search  - counts how many words the query shares with each entry.

Both methods search the exact same text (question + answer) from the same dataset.

Run the interactive search with:
    python search.py

Or run a single query:
    python search.py --query "how do computers understand text" --mode both
"""

import argparse
import json
import os
import re

import numpy as np

# ---- Settings ---------------------------------------------------------------
MODEL_NAME = "all-MiniLM-L6-v2"
DATASET_PATH = os.path.join("data", "dataset.json")
EMBEDDINGS_PATH = os.path.join("embeddings", "dataset_embeddings.npy")
TOP_K = 3  # how many results to show

# Very common words that carry little meaning. Keyword search ignores them,
# otherwise "what is the ..." would match almost every FAQ entry.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
    "what", "which", "who", "how", "why", "when", "where", "do", "does", "did",
    "of", "to", "in", "on", "for", "and", "or", "with", "by", "at", "as",
    "from", "it", "its", "that", "this", "these", "those", "can", "you",
    "your", "i", "me", "my", "we", "they", "so", "if", "than", "then", "there",
}


# ---- Loading data -----------------------------------------------------------
def load_dataset(path=DATASET_PATH):
    """Load the FAQ entries from the JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_embeddings(path=EMBEDDINGS_PATH):
    """Load the cached embeddings that embed_data.py saved."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Please run 'python embed_data.py' first."
        )
    return np.load(path)


def build_document_text(entry):
    """Same text that embed_data.py embedded: question + answer."""
    return f"{entry['question']} {entry['answer']}"


# ---- Semantic search --------------------------------------------------------
def cosine_similarity(query_vector, doc_vectors):
    """
    Cosine similarity between ONE query vector and MANY document vectors.

        cosine(a, b) = (a . b) / (|a| * |b|)

    query_vector: shape (384,)
    doc_vectors:  shape (num_docs, 384)
    returns:      shape (num_docs,) - one score per document, between -1 and 1
    """
    dot_products = doc_vectors @ query_vector               # a . b for every doc
    doc_norms = np.linalg.norm(doc_vectors, axis=1)         # |b| for every doc
    query_norm = np.linalg.norm(query_vector)               # |a|
    return dot_products / (doc_norms * query_norm)


def semantic_search(query, model, doc_embeddings, dataset, top_k=TOP_K):
    """Return the top_k entries most similar in meaning to the query."""
    query_vector = model.encode(query)                       # embed the query
    scores = cosine_similarity(query_vector, doc_embeddings)
    best_indices = np.argsort(scores)[::-1][:top_k]          # highest scores first
    return [(dataset[i], float(scores[i])) for i in best_indices]


# ---- Keyword search ---------------------------------------------------------
def tokenize(text):
    """Lowercase the text and split it into words, dropping stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOP_WORDS}


def keyword_search(query, dataset, top_k=TOP_K):
    """
    Basic keyword search using word overlap.
    Score = how many (non-stop) query words also appear in the FAQ entry.
    Entries with zero overlap are not returned.
    """
    query_words = tokenize(query)
    results = []
    for entry in dataset:
        overlap = query_words & tokenize(build_document_text(entry))
        if overlap:
            results.append((entry, len(overlap), sorted(overlap)))
    results.sort(key=lambda r: r[1], reverse=True)           # most overlap first
    return results[:top_k]


# ---- Printing ---------------------------------------------------------------
def print_semantic_results(results):
    print("\n  SEMANTIC SEARCH (cosine similarity)")
    for rank, (entry, score) in enumerate(results, start=1):
        print(f"   {rank}. [{score:.4f}] {entry['question']}")
        print(f"      {entry['answer']}")


def print_keyword_results(results):
    print("\n  KEYWORD SEARCH (word overlap)")
    if not results:
        print("   No entries share any words with your query.")
    for rank, (entry, count, words) in enumerate(results, start=1):
        print(f"   {rank}. [{count} shared: {', '.join(words)}] {entry['question']}")
        print(f"      {entry['answer']}")


def run_query(query, mode, model, doc_embeddings, dataset):
    """Run one query using the chosen mode: semantic, keyword or both."""
    print(f"\nQuery: {query}")
    if mode in ("semantic", "both"):
        print_semantic_results(semantic_search(query, model, doc_embeddings, dataset))
    if mode in ("keyword", "both"):
        print_keyword_results(keyword_search(query, dataset))


# ---- Command-line interface -------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Semantic + keyword search over an AI/Python FAQ.")
    parser.add_argument("--query", help="Run a single query and exit.")
    parser.add_argument("--mode", choices=["semantic", "keyword", "both"], default="semantic",
                        help="Which search to use (default: semantic).")
    args = parser.parse_args()

    dataset = load_dataset()
    doc_embeddings = load_embeddings()
    if len(dataset) != len(doc_embeddings):
        raise ValueError("Dataset and embeddings do not match. Re-run 'python embed_data.py'.")

    # Imported here so that '--help' and errors above are fast.
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)

    # One-shot mode
    if args.query:
        run_query(args.query, args.mode, model, doc_embeddings, dataset)
        return

    # Interactive mode
    mode = args.mode
    print("=" * 60)
    print(" Semantic Search Engine - AI & Python FAQ")
    print("=" * 60)
    print(f"Loaded {len(dataset)} FAQ entries. Current mode: {mode}")
    print("Type a question to search.")
    print("Commands: 'mode semantic' | 'mode keyword' | 'mode both' | 'exit'")

    while True:
        try:
            query = input("\nSearch> ").strip()
        except (EOFError, KeyboardInterrupt):   # Ctrl+D / Ctrl+C
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() == "exit":
            print("Goodbye!")
            break
        if query.lower().startswith("mode "):
            new_mode = query.lower().split(maxsplit=1)[1]
            if new_mode in ("semantic", "keyword", "both"):
                mode = new_mode
                print(f"Mode set to: {mode}")
            else:
                print("Unknown mode. Use: semantic, keyword or both.")
            continue

        run_query(query, mode, model, doc_embeddings, dataset)


if __name__ == "__main__":
    main()
