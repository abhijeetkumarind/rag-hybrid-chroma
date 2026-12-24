# 07. Hybrid Search & Reciprocal Rank Fusion (RRF)

While vector search is revolutionary for semantic understanding, relying solely on vector embeddings in production RAG systems often leads to surprising search failures.

In this article, we will explain why single-search strategies fail, explore **Hybrid Search** (combining vector search with BM25 keyword search), and break down **Reciprocal Rank Fusion (RRF)** in simple terms.

---

## 1. Why Pure Vector Search Fails in Production

Vector embedding models are trained to compress conceptual meaning into numbers. While they excel at broad concepts, they frequently struggle with:

- **Exact Part Numbers or IDs**: Searching for `"Error Code ERR-9042"` might return general error paragraphs instead of the exact document mentioning `ERR-9042`.
- **Proper Names & Acronyms**: Searching for a specific person's name (e.g., `"Abhijit Kumar"`) or rare company acronyms often produces poor vector distance matches.
- **Short Technical Queries**: Searching for `"Python 3.12 GIL"` can return generic Python articles rather than exact GIL references.

Conversely, traditional keyword search (**BM25**) excels at exact string matching, but fails completely when users use synonyms (e.g., searching for `"car"` fails to match `"automobile"`).

---

## 2. What is Hybrid Search?

**Hybrid Search** combines dense vector search (semantic meaning) and sparse keyword search (exact word matches) in parallel, merging their results into a single unified search output.

```text
                     User Query
                         │
           ┌─────────────┴─────────────┐
           ▼                           ▼
  Dense Vector Search        Sparse BM25 Search
 (Semantic Meaning)          (Exact Keywords)
           │                           │
           └─────────────┬─────────────┘
                         ▼
             Reciprocal Rank Fusion
             (Merged & Ranked List)
```

By running both algorithms simultaneously, Hybrid Search ensures that your RAG pipeline catches both conceptual intent and exact keyword hits.

---

## 3. Demystifying Reciprocal Rank Fusion (RRF)

When you run vector search and BM25 search, they return two completely different scoring systems:
- Vector search outputs **Cosine Similarity** scores (between 0.0 and 1.0).
- BM25 search outputs **Term Frequency** scores (unbounded numbers like 14.52 or 3.81).

Because these raw score numbers cannot be directly added together, we use **Reciprocal Rank Fusion (RRF)**. RRF ignores raw score values and looks only at the **rank position** (1st place, 2nd place, 3rd place) of each document in both result lists.

### The RRF Formula
$$ \text{RRF\_Score}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)} $$

Where:
- $d$ is a candidate document chunk.
- $M$ is the set of search algorithms (Vector Search and BM25).
- $r_m(d)$ is the rank position of document $d$ in algorithm $m$ (1-indexed).
- $k$ is a constant smoothing factor (typically set to $60$).

If a document finishes 1st in Vector Search ($r=1$) and 2nd in BM25 Search ($r=2$):
$$ \text{RRF\_Score} = \frac{1}{60 + 1} + \frac{1}{60 + 2} = \frac{1}{61} + \frac{1}{62} = 0.01639 + 0.01612 = 0.03251 $$

Documents that perform well across both retrieval strategies earn the highest RRF scores and rise to the top!

---

## 4. Practical Implementation: Hybrid Search Code

Let us inspect how our system implements Hybrid Search and RRF in `app/core/dependencies.py` and `app/retrievers/hybrid.py`.

### Code

```python
import re
import logging
from rank_bm25 import BM25Okapi
from app.core.dependencies import building_indexes, tokenizer, reciprocal_rank_fusion
from app.core.constants import VECTOR_TOP_K, BM25_TOP_K

def hybrid_search(query: str):
    """
    Perform hybrid retrieval by combining Vector similarity search
    and BM25 keyword search using Reciprocal Rank Fusion (RRF).
    """
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    # 1. Retrieve cached vector store, BM25 index, and document chunks
    vector_store, bm25, chunks = building_indexes()

    # 2. Strategy A: Semantic Vector Search (Top 3)
    vector_results = vector_store.similarity_search(
        query,
        k=VECTOR_TOP_K,
    )

    # 3. Strategy B: Keyword BM25 Search (Top 3)
    query_tokens = tokenizer(query)
    bm25_scores = bm25.get_scores(query_tokens)

    # Get indices of top BM25 scoring chunks
    top_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[:BM25_TOP_K]

    keyword_results = [chunks[i] for i in top_indices]

    # 4. Merge and re-rank results using Reciprocal Rank Fusion
    return reciprocal_rank_fusion(
        [vector_results, keyword_results],
        k=60
    )
```

---

## 5. Code Explanation & Breakdown

Let us analyze this code systematically:

### What the Code Does
1. `building_indexes()` loads the cached Chroma vector store and builds the in-memory BM25 index from stored text chunks.
2. Executes vector search to get the top 3 semantic matches (`VECTOR_TOP_K = 3`).
3. Tokenizes the query string and evaluates BM25 scores across all chunks to get the top 3 keyword matches (`BM25_TOP_K = 3`).
4. Passes both result lists into `reciprocal_rank_fusion()`, which merges duplicate documents and calculates unified RRF scores.

### Input
A query string (e.g., `"What is the candidate's experience with Python and FastAPI?"`).

### Output
A single merged list of `Document` objects sorted in descending order of RRF rank score.

### Why Required in RAG Pipeline
Hybrid search ensures our pipeline catches both semantic meaning and exact keywords, dramatically boosting retrieval recall over single-search systems.

---

## 6. Reciprocal Rank Fusion Function Implementation

Here is the exact RRF helper function from `app/core/dependencies.py`:

```python
def reciprocal_rank_fusion(result_list, k=60):
    scores = {}
    lookup = {}

    for results in result_list:
        for rank, doc in enumerate(results):
            # Unique identifier key based on content and metadata
            key = (
                doc.page_content,
                doc.metadata.get("source"),
                doc.metadata.get("page"),
            )

            lookup[key] = doc
            # Apply RRF score formula: 1 / (k + rank + 1)
            scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)

    # Sort documents by combined RRF score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [lookup[key] for key, _ in ranked]
```

---

## 7. Key Takeaways for Developers

- **Never Rely on Vector Search Alone**: Hybrid search is mandatory for production enterprise RAG systems.
- **RRF Simplifies Score Merging**: Use RRF to combine different retrieval algorithms without worrying about raw score scaling.
- **Cache In-Memory BM25**: Build the BM25 corpus index once upon startup to avoid rebuilding it during live queries.

In the next article, we will examine **Reranking** and see how a Cross-Encoder model refines our hybrid search candidates!
