"""
run_comparison.py
-----------------
Runs a fixed list of test queries through BOTH search methods and prints the
results as Markdown. The tables in comparison.md came from this script.

Run it with:
    python run_comparison.py
"""

from sentence_transformers import SentenceTransformer

import search

TEST_QUERIES = [
    "How do computers understand human language?",
    "How can I stop my model from memorizing the training data?",
    "Which hardware makes neural network training faster?",
    "A tool for installing libraries",
    "How do I stop my program from crashing when something goes wrong?",
    "Finding documents by meaning instead of exact words",
    "What is a virtual environment?",
    "NumPy",
]


def main():
    dataset = search.load_dataset()
    embeddings = search.load_embeddings()
    model = SentenceTransformer(search.MODEL_NAME)

    for number, query in enumerate(TEST_QUERIES, start=1):
        print(f"### Query {number}: \"{query}\"\n")

        print("**Keyword search (shared words):**\n")
        keyword_results = search.keyword_search(query, dataset)
        if not keyword_results:
            print("- *(no results - no shared words)*")
        for entry, count, words in keyword_results:
            print(f"- {entry['question']} — {count} shared ({', '.join(words)})")

        print("\n**Semantic search (cosine similarity):**\n")
        for entry, score in search.semantic_search(query, model, embeddings, dataset):
            print(f"- {entry['question']} — {score:.4f}")
        print()


if __name__ == "__main__":
    main()
