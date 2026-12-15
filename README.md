# Semantic Search Engine - Embeddings & Semantic Search

**PromptForge Virtual Internship - Week 2**

A small command-line search engine over an AI & Python FAQ. It lets you search in two ways and compare them:

- **Semantic search**, which understands the *meaning* of your question using embeddings.
- **Keyword search**, which only looks for shared words.

---

## Project overview

Traditional search only matches words. If you type "a tool for installing libraries", a keyword search will not find an FAQ entry about *pip*, because the entry never uses those words. A semantic search can, because it compares **meaning**.

This project:

1. Stores 38 AI and Python FAQ entries in `data/dataset.json`.
2. Converts every entry into a 384-number vector (an *embedding*) using the pretrained model `all-MiniLM-L6-v2`, and saves them once to disk.
3. Converts your search query into a vector, then ranks FAQ entries by **cosine similarity** (calculated with NumPy) and shows the top 3.
4. Also provides a basic keyword (word-overlap) search so you can compare the two methods.

## Features

- Pretrained `all-MiniLM-L6-v2` embeddings (384 dimensions)
- Cached embeddings: generated once and reloaded from `embeddings/dataset_embeddings.npy`, not recomputed for every query
- Cosine similarity written by hand with NumPy
- Top 3 results with similarity scores
- Interactive command-line interface (type `exit` to quit)
- Switchable search mode: `semantic`, `keyword` or `both`
- Single-query mode: `python search.py --query "..."`
- `run_comparison.py` to reproduce the results in `comparison.md`

## Technologies

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Programming language (developed and tested with 3.12) |
| sentence-transformers | Loads the pretrained model and creates embeddings |
| `all-MiniLM-L6-v2` | The pretrained embedding model |
| NumPy | Stores vectors and calculates cosine similarity |

## Folder structure

```
semantic-search-engine/
├── data/
│   └── dataset.json              # 38 AI & Python FAQ entries
├── embeddings/
│   └── dataset_embeddings.npy    # saved embeddings (created by embed_data.py)
├── embed_data.py                 # step 1: generate and save embeddings
├── search.py                     # step 2: semantic + keyword search, interactive CLI
├── run_comparison.py             # extra: runs the test queries used in comparison.md
├── comparison.md                 # keyword vs semantic comparison (real test results)
├── reflections.md                # written reflection on embeddings and ChromaDB
├── requirements.txt              # Python dependencies
└── README.md                     # this file
```

## Installation

1. **Open a terminal** and go into the project folder:

   ```bash
   cd semantic-search-engine
   ```

2. **(Recommended) Create a virtual environment** so the packages stay separate from other projects:

   ```bash
   python -m venv venv

   # Activate it:
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\activate           # Windows
   ```

3. **Install the dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   This installs `sentence-transformers` (which also installs PyTorch, a fairly large download) and `numpy`.

> The first time the model is used, it is downloaded automatically (about 90 MB). You need an internet connection for that first run. After that it is cached on your computer.

## How to generate embeddings

A ready-made `embeddings/dataset_embeddings.npy` is already included, but you should run this step yourself if you change `data/dataset.json`:

```bash
python embed_data.py
```

Expected output:

```
Loaded 38 FAQ entries from data/dataset.json
Loading model 'all-MiniLM-L6-v2' ...
Embedding matrix shape: (38, 384)
  -> 38 entries, each a vector of 384 numbers
Saved embeddings to embeddings/dataset_embeddings.npy
```

(You will also see a small progress bar while it runs.) The shape `(38, 384)` means 38 entries, each represented by 384 numbers.

> **Important:** if you add or edit FAQ entries, run `embed_data.py` again. `search.py` will stop with an error if the number of entries and the number of saved embeddings do not match.

## How to run the search engine

Always run commands from inside the `semantic-search-engine` folder (the scripts use relative paths).

**Interactive mode:**

```bash
python search.py
```

Type a question and press Enter. Commands:

| Command | What it does |
|---------|--------------|
| `mode semantic` | Use semantic search only (default) |
| `mode keyword` | Use keyword search only |
| `mode both` | Show both results together |
| `exit` | Quit the program |

**Single query:**

```bash
python search.py --query "A tool for installing libraries" --mode both
```

**Reproduce the comparison results:**

```bash
python run_comparison.py
```

## Example queries and outputs

These outputs were copied from real runs of the program. The similarity scores may differ very slightly on your machine, but the ranking should be the same.

### Example 1 — different wording (semantic search wins)

```bash
python search.py --query "A tool for installing libraries"
```

```
Query: A tool for installing libraries

  SEMANTIC SEARCH (cosine similarity)
   1. [0.3435] What is pip?
      pip is Python's package installer. It downloads and installs libraries from the Python Package Index (PyPI), for example with the command pip install numpy, and can install everything listed in a requirements.txt file.
   2. [0.2593] What is PyTorch?
      PyTorch is an open-source deep learning framework for Python. ...
   3. [0.2534] What is scikit-learn?
      scikit-learn is a Python library of classic machine learning algorithms such as linear regression, ...
```

The query shares almost no words with the *pip* entry, but the meaning matches. (The `...` above only shortens the output for this README; the program prints the full answers.)

### Example 2 — comparing both methods

```bash
python search.py --query "Which hardware makes neural network training faster?" --mode both
```

```
Query: Which hardware makes neural network training faster?

  SEMANTIC SEARCH (cosine similarity)
   1. [0.5090] Why is a GPU better than a CPU for training AI models?
   2. [0.3859] What is a neural network?
   3. [0.3504] What is deep learning?

  KEYWORD SEARCH (word overlap)
   1. [3 shared: network, neural, training] What is a neural network?
   2. [2 shared: network, neural] What is the transformer architecture?
   3. [2 shared: neural, training] Why is a GPU better than a CPU for training AI models?
```

(Answer text hidden here to save space; the program prints it.) Semantic search ranks the GPU entry first. Keyword search ranks it third because it only counts shared words.

### Example 3 — interactive session

```
$ python search.py
============================================================
 Semantic Search Engine - AI & Python FAQ
============================================================
Loaded 38 FAQ entries. Current mode: semantic
Type a question to search.
Commands: 'mode semantic' | 'mode keyword' | 'mode both' | 'exit'

Search> how do computers understand human language
...top 3 results with scores...

Search> exit
Goodbye!
```

## How it works (short version)

1. `embed_data.py` turns each FAQ entry (question + answer) into a vector and saves all vectors to a `.npy` file.
2. `search.py` loads the dataset and the saved vectors (no re-embedding of the dataset needed).
3. Your query is turned into a vector by the same model.
4. Cosine similarity `(a · b) / (|a| × |b|)` is computed between the query vector and every FAQ vector using NumPy.
5. The 3 highest scores are shown.

## Troubleshooting

- **"Could not find 'embeddings/dataset_embeddings.npy'"** → run `python embed_data.py` first.
- **"Dataset and embeddings do not match"** → you changed the dataset; run `python embed_data.py` again.
- **Model download fails** → check your internet connection; the model is downloaded from Hugging Face the first time.
- **`FileNotFoundError` for `data/dataset.json`** → make sure you are running the commands from inside the `semantic-search-engine` folder.

## Known limitations

- Semantic search **always returns 3 results**, even for a nonsense query (the scores will just be low). There is no minimum-score cutoff.
- The keyword search is intentionally basic: no stemming, synonyms or word weighting, so "install" and "installing" are different words.
- All embeddings are kept in memory, which works for 38 entries but not for millions. See `reflections.md` for how ChromaDB addresses this.

More on the results is in `comparison.md`, and the concepts are explained in `reflections.md`.
