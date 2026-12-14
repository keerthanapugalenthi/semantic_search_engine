# Reflections — Week 2: Embeddings & Semantic Search

## What are embeddings?

An embedding is a list of numbers (a **vector**) that represents the meaning of a piece of data, such as a word, a sentence or an image. In this project every FAQ entry becomes a vector of **384 numbers**.

The key idea is that the numbers are arranged so that **similar meanings end up close together** in vector space. "What is pip?" and "A tool for installing libraries" use different words, but their vectors point in similar directions. Computers cannot compare "meaning" directly, but they can compare numbers quickly, so embeddings turn a language problem into a maths problem.

## How does sentence-transformers work?

`sentence-transformers` is a Python library that wraps pretrained transformer models and makes it easy to turn sentences into embeddings. This project uses `all-MiniLM-L6-v2`. Roughly, the steps for one sentence are:

1. **Tokenization** — the text is split into word pieces (tokens), and each token becomes an ID.
2. **Transformer** — a small BERT-style transformer (6 layers) reads all the tokens. Using *attention*, each token's representation is updated using the other tokens around it, so the word "bank" gets a different representation in "river bank" and "bank loan". The output is one vector per token.
3. **Pooling** — the token vectors are averaged (mean pooling) into **one fixed-size vector** (384 numbers) for the whole sentence, no matter how long it was.
4. **Normalization** — the vector is scaled to length 1 (this is part of this model's pipeline).

The model was pretrained by its authors on a very large collection of sentence pairs using *contrastive learning*: sentences that belong together are pulled closer, and unrelated ones are pushed apart. That is why it gives good "meaning" vectors without any training on our side. We only call `model.encode(...)`.

## What does cosine similarity mean?

Cosine similarity measures how similar two vectors are by looking at the **angle** between them, not their length:

```
cosine(a, b) = (a · b) / (|a| × |b|)
```

- **1** → same direction (very similar meaning)
- **0** → unrelated (at 90°)
- **-1** → opposite directions

In `search.py` this is calculated with NumPy: a matrix–vector product gives all the dot products at once, and `np.linalg.norm` gives the lengths. I checked my function against scikit-learn's implementation and the results agreed to about 1e-9.

Cosine similarity is preferred over plain distance because the *direction* of an embedding carries the meaning, and it is not affected by the vector's length.

## Where semantic search performs better than keyword search

From my test runs (see `comparison.md`):

- **Different wording for the same idea.** "Which hardware makes neural network training faster?" found the GPU-vs-CPU entry first, even though the query never says "GPU". "A tool for installing libraries" found the `pip` entry, which keyword search missed completely.
- **Questions phrased naturally.** People rarely type the exact words used in a document, and semantic search copes with this.
- **Better ranking of the lower results.** Keyword search often gives ties on common words ("data", "model", "training"), while embeddings rank by overall meaning.

Keyword search still has strengths: it is simple, fast, needs no model, can explain exactly why something matched, and handles exact terms and identifiers well.

## Limitations of an in-memory search approach

This project loads every embedding into a NumPy array in RAM and compares the query against **all** of them each time. That is perfect for 38 entries, but it has limits:

- **Scale.** The search cost grows linearly with the number of documents (a brute-force scan). With millions of documents it gets slow and uses a lot of memory.
- **No persistence management.** I save one `.npy` file. If the dataset changes, I must re-embed and overwrite everything. There is no way to add, update or delete a single entry safely.
- **Startup cost.** Everything must be loaded into memory every time the program starts.
- **No metadata filtering.** I cannot ask for "only entries about Python" without writing extra code.
- **Single process.** The array lives inside one Python program, so several users or services cannot share it.
- **Always returns something.** There is no similarity threshold, so a nonsense query such as "xyzzy qwerty" still returns three results (with low scores of about 0.12–0.17 in my test).
- **Model limits.** `all-MiniLM-L6-v2` reads only about 256 word pieces, so long documents would be truncated unless split into chunks, and it was trained mostly on English text.

## How ChromaDB helps manage vector embeddings at scale

ChromaDB is an open-source **vector database** built to store and search embeddings. Based on what I have learned about it, it would help in these ways (I have not built it into this project yet):

- **Persistent storage.** Embeddings, the original text and metadata are stored on disk together, so there is no manual `.npy` handling.
- **Efficient nearest-neighbour search.** It uses indexes (such as HNSW) for *approximate* nearest-neighbour search, so queries do not have to compare against every vector.
- **Add, update and delete.** Individual records can be changed without rebuilding everything.
- **Metadata filtering.** Queries can be combined with filters such as `category = "python"`.
- **Built-in embedding support.** Collections can generate embeddings for you with an embedding function, and ChromaDB can store and return the document text alongside the results.
- **Simple API.** A few calls (`add`, `query`) replace much of the code I wrote by hand, such as the similarity calculation and the sorting.

For a small learning project, an in-memory NumPy search is easier to understand and is great for learning what happens inside. For a real application with many documents, a vector database like ChromaDB is the better tool.
