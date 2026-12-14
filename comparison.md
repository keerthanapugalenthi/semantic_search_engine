# Keyword Search vs Semantic Search — Comparison

This file compares the two search methods in this project on the **same dataset** (38 AI & Python FAQ entries, searching the question + answer text of each entry).

- **Keyword search** counts how many (non-stop) words the query shares with an entry. No stemming, no synonyms, no word weighting. Ties are broken by the order of the entries in `dataset.json`.
- **Semantic search** embeds the query with `all-MiniLM-L6-v2` and ranks entries by cosine similarity (NumPy) to the cached entry embeddings.

## How these results were produced

Every result below is the **unedited output of `python run_comparison.py`** (top 3 results per method). Nothing was typed in by hand. You can re-run the script yourself to reproduce them.

> **Note about scores:** the cosine scores are only meaningful relative to each other for one query. A score of 0.34 can still be the correct top result (see Query 4). Also, the model weights used when generating these numbers were loaded from a packaged copy of `all-MiniLM-L6-v2` (stored in half precision and converted to full precision), because the Hugging Face download site was not reachable from the environment where I tested. If you run the script with the official download, your scores may differ slightly in the later decimal places, but the rankings are expected to be the same. I could not verify this against the official download.

## Test queries and results

### Query 1: "How do computers understand human language?"

**Keyword search (shared words):**

- What is natural language processing? — 4 shared (computers, human, language, understand)
- What is artificial intelligence? — 2 shared (human, language)
- What is machine learning? — 1 shared (computers)

**Semantic search (cosine similarity):**

- What is natural language processing? — 0.4106
- What is the transformer architecture? — 0.3559
- What is a large language model? — 0.3210

### Query 2: "How can I stop my model from memorizing the training data?"

**Keyword search (shared words):**

- What is overfitting and how can it be prevented? — 3 shared (data, model, training)
- Why do we split data into training, validation and test sets? — 3 shared (data, model, training)
- What is fine-tuning a model? — 3 shared (data, model, training)

**Semantic search (cosine similarity):**

- What is overfitting and how can it be prevented? — 0.4327
- What is fine-tuning a model? — 0.3946
- What is a large language model? — 0.3290

### Query 3: "Which hardware makes neural network training faster?"

**Keyword search (shared words):**

- What is a neural network? — 3 shared (network, neural, training)
- What is the transformer architecture? — 2 shared (network, neural)
- Why is a GPU better than a CPU for training AI models? — 2 shared (neural, training)

**Semantic search (cosine similarity):**

- Why is a GPU better than a CPU for training AI models? — 0.5090
- What is a neural network? — 0.3859
- What is deep learning? — 0.3504

### Query 4: "A tool for installing libraries"

**Keyword search (shared words):**

- What is Python and why is it popular for AI? — 1 shared (libraries)
- What is NumPy? — 1 shared (libraries)
- What is a virtual environment in Python? — 1 shared (installing)

**Semantic search (cosine similarity):**

- What is pip? — 0.3435
- What is PyTorch? — 0.2593
- What is scikit-learn? — 0.2534

### Query 5: "How do I stop my program from crashing when something goes wrong?"

**Keyword search (shared words):**

- How do you handle errors in Python? — 3 shared (crashing, goes, program)

**Semantic search (cosine similarity):**

- How do you handle errors in Python? — 0.5332
- What is overfitting and how can it be prevented? — 0.2858
- What is fine-tuning a model? — 0.1937

### Query 6: "Finding documents by meaning instead of exact words"

**Keyword search (shared words):**

- What is the difference between keyword search and semantic search? — 4 shared (documents, exact, meaning, words)
- What is semantic search? — 3 shared (documents, exact, meaning)
- What are word embeddings? — 2 shared (meaning, words)

**Semantic search (cosine similarity):**

- What is semantic search? — 0.5165
- What is the difference between keyword search and semantic search? — 0.4316
- What is Retrieval-Augmented Generation (RAG)? — 0.3720

### Query 7: "What is a virtual environment?"

**Keyword search (shared words):**

- What is a virtual environment in Python? — 2 shared (environment, virtual)

**Semantic search (cosine similarity):**

- What is a virtual environment in Python? — 0.6546
- What is artificial intelligence? — 0.2294
- What is machine learning? — 0.2263

### Query 8: "NumPy"

**Keyword search (shared words):**

- What is Python and why is it popular for AI? — 1 shared (numpy)
- What is NumPy? — 1 shared (numpy)
- What is pip? — 1 shared (numpy)

**Semantic search (cosine similarity):**

- What is NumPy? — 0.7447
- What is PyTorch? — 0.3118
- What is Python and why is it popular for AI? — 0.3087

## Summary table

"Relevant" below is **my own judgement** of which FAQ entry actually answers the query.

| # | Query | Keyword search: best entry ranked #1? | Semantic search: best entry ranked #1? |
|---|-------|----------------------------------------|-----------------------------------------|
| 1 | How do computers understand human language? | Yes (NLP) | Yes (NLP) |
| 2 | How can I stop my model from memorizing the training data? | Yes, but only through a 3-way tie broken by dataset order | Yes (overfitting, 0.4327) |
| 3 | Which hardware makes neural network training faster? | **No** — GPU entry is only #3 | **Yes** (GPU, 0.5090) |
| 4 | A tool for installing libraries | **No** — `pip` entry not returned at all | **Yes** (pip, 0.3435) |
| 5 | How do I stop my program from crashing when something goes wrong? | Yes (error handling) | Yes (error handling, 0.5332) |
| 6 | Finding documents by meaning instead of exact words | Yes (keyword vs semantic) | Yes (semantic search, 0.5165) |
| 7 | What is a virtual environment? | Yes | Yes (0.6546) |
| 8 | NumPy | **No** — 3-way tie, NumPy entry only #2 | **Yes** (NumPy, 0.7447) |

On these 8 queries, semantic search put the right entry first every time, while keyword search did so 5 times (and one of those 5 relied on a tie-break). That is a small, hand-picked test set, so treat it as an illustration, not a benchmark.

## Examples where semantic search finds relevant content despite different wording

1. **Query 3 — "Which hardware makes neural network training faster?"**
   The correct entry is *"Why is a GPU better than a CPU for training AI models?"*. The query never says "GPU", "CPU" or "better". Semantic search ranked it first (0.5090). Keyword search ranked it third, behind *"What is a neural network?"* which merely shares the words "neural", "network" and "training".

2. **Query 4 — "A tool for installing libraries"**
   The correct entry is *"What is pip?"* (the answer says "package installer"). The words "tool" and "installing" do not appear there. Keyword search returned three unrelated entries because they contained "libraries" or "installing" in passing, and **missed pip entirely**. Semantic search returned pip first (0.3435).

3. **Query 2 — "How can I stop my model from memorizing the training data?"**
   The word "memorizing" is not what the user needs to match; the concept is *overfitting*. Semantic search ranked the overfitting entry first (0.4327). Keyword search also listed it first, but only because three entries tied on the generic words "data", "model" and "training" and overfitting came first in the file. The other two tied entries (train/validation/test split, fine-tuning) are not good answers.

4. **Query 8 — "NumPy"** (a single word)
   Even for a one-word query, semantic search ranked *"What is NumPy?"* first (0.7447), while keyword search gave three entries a score of 1 each (any entry mentioning "numpy" at all), with the NumPy entry only second.

## Where the two methods behave the same (or keyword search does fine)

- **Query 7 — "What is a virtual environment?"** uses the same words as the entry, so keyword search finds it with no problem. Both methods agree.
- **Query 5 — "How do I stop my program from crashing when something goes wrong?"** Keyword search found the right entry only because its answer text happens to contain "program" and "crashing". It returned just one result, which was correct. With different wording it would likely have failed (compare Query 4).
- **Query 6** and **Query 1** share enough words with the right entries that both methods work. Semantic search still gave a more sensible 2nd and 3rd result for Query 1 (transformer architecture and large language model) than keyword search (artificial intelligence and machine learning).

## Clear comparison of both methods

| | Keyword search (word overlap) | Semantic search (embeddings + cosine) |
|---|---|---|
| **What it compares** | Exact shared words | Meaning, via 384-dimensional vectors |
| **Different wording / synonyms** | Fails (e.g. "installing libraries" vs "package installer") | Works well (Queries 2, 3, 4) |
| **Exact terms and names** | Works, but cannot tell which match is *most* relevant in this basic version | Works too (Query 8) |
| **Speed and setup** | No model, instant, nothing to download | Needs a model download and a one-time embedding step |
| **Explainability** | Very clear: you can see exactly which words matched | A single opaque number; hard to say *why* it matched |
| **Returns "no result"?** | Yes, when nothing overlaps | No. It always returns the top 3, even for nonsense: the query "xyzzy qwerty" returned three entries with scores of 0.1663, 0.1599 and 0.1224 (observed in a test run of `search.py`). A minimum score threshold would be needed to hide these. |
| **Extra dependencies** | None | `sentence-transformers`, PyTorch, NumPy |

## Conclusions

- Semantic search is clearly better when users describe a concept in their own words, which is how people usually ask questions.
- Keyword search is still useful: it is simple, transparent, needs no model, and handles queries that reuse the document's exact words.
- The keyword search here is deliberately **basic**. Its weak results on Queries 2 and 8 come partly from that simplicity (all words count equally, no stemming). Improved keyword methods such as TF-IDF or BM25 would do better, but they still cannot match words that do not appear in the text.
- In real systems, the two are often combined (hybrid search).
- Semantic search is not perfect either: its scores are not probabilities, and its 2nd and 3rd results can be weak (for example, *PyTorch* and *scikit-learn* in Query 4 score only about 0.25).
