# 08. Precision Reranking with Cross-Encoders

In the previous article, we explored how **Hybrid Search** combines vector search and BM25 search to retrieve top candidate document chunks. However, initial search algorithms prioritize speed over deep semantic reasoning.

To achieve production-grade precision, RAG architectures apply a second-stage refinement process known as **Reranking**. In this article, we will explain why reranking is essential, compare Bi-Encoders and Cross-Encoders, and inspect how our project implements reranking using open-source models.

---

## 1. Why Retrieved Documents Need Reranking

Initial retrieval algorithms (like vector search and BM25) evaluate text using fast, independent calculations:
- Vector search embeds the query and document chunks *independently*.
- BM25 calculates word frequency counters *independently*.

Because these initial methods process queries and documents separately, they can retrieve false positives — chunks that contain matching keywords or similar broad topics, but do not actually answer the specific question asked.

**Reranking** acts as a high-precision quality filter. It takes the top candidate chunks retrieved by Hybrid Search and evaluates each chunk *together with the question* using a specialized neural network model.

---

## 2. Bi-Encoder vs Cross-Encoder Architecture

To understand why rerankers are so accurate, we must contrast two neural network architectures:

```text
Bi-Encoder Architecture (Fast Search):
Query String    ──────► [Embedding Model] ──────► Query Vector ──┐
                                                                 ├─► Cosine Distance
Document Text   ──────► [Embedding Model] ──────► Doc Vector   ──┘

Cross-Encoder Architecture (Deep Reranking):
(Query String + Document Text) ──────► [Cross-Encoder Model] ──────► Relevance Score (0 to 1)
```

### Bi-Encoders (Used in Vector Search)
- Encodes query and document into vectors separately.
- **Advantage**: Ultra-fast (can search millions of vectors in milliseconds).
- **Disadvantage**: Cannot capture fine-grained interactions between query words and document words.

### Cross-Encoders (Used in Reranking)
- Passes the query string and document chunk into the self-attention mechanism *simultaneously*.
- **Advantage**: Extremely accurate relevance scoring.
- **Disadvantage**: Computationally expensive (cannot run against millions of documents).

By combining both in a two-stage architecture — using Bi-Encoders for fast initial candidate retrieval and Cross-Encoders for final reranking — we get the best of both worlds: speed and precision!

---

## 3. Our Project Model: `ms-marco-TinyBERT-L-2-v2`

In our codebase (`app/core/constants.py`), we configure our reranking model:
`RE_RANKING_MODEL = 'cross-encoder/ms-marco-TinyBERT-L-2-v2'`

### Key Attributes:
- **Model Type**: Cross-Encoder distilled from TinyBERT.
- **Training Dataset**: Fine-tuned on MS MARCO (Microsoft Machine Reading Comprehension dataset).
- **Footprint**: Extremely compact and lightweight, executing in milliseconds on standard CPU hardware.
- **Final Top-K Selection**: In `app/core/constants.py`, we set `FINAL_TOP_K = 2`.

---

## 4. Practical Implementation: Reranking Code

Let us examine how our system implements reranking in `app/retrievers/reranker.py`.

### Code

```python
from functools import lru_cache
from sentence_transformers import CrossEncoder
from app.core.constants import RE_RANKING_MODEL, FINAL_TOP_K

@lru_cache(maxsize=1)
def get_reranker():
    """
    Load and cache the CrossEncoder reranking model in memory.
    """
    return CrossEncoder(RE_RANKING_MODEL)

def rerank(query: str, docs: list):
    """
    Re-score candidate document chunks using CrossEncoder
    and return the top FINAL_TOP_K most relevant chunks.
    """
    if not docs:
        return []

    # 1. Fetch cached CrossEncoder instance
    reranker = get_reranker()

    # 2. Construct pair inputs: [[query, doc_text_1], [query, doc_text_2], ...]
    pairs = [[query, d.page_content] for d in docs]

    # 3. Predict exact relevance scores for all candidate pairs
    scores = reranker.predict(pairs)

    # 4. Pair scores with documents and sort in descending order
    ranked = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )

    # 5. Return top FINAL_TOP_K (top 2) highest-scoring documents
    return [doc for _, doc in ranked[:FINAL_TOP_K]]
```

---

## 5. Code Explanation & Breakdown

Let us analyze this code systematically:

### What the Code Does
1. `get_reranker()` loads and caches the `CrossEncoder` model in memory using `@lru_cache`.
2. Formats candidate documents into text pairs `[query, document_text]`.
3. Passes pairs into `reranker.predict()`, which outputs a raw relevance score for each document.
4. Sorts documents by score and slices the top 2 highest-scoring chunks (`FINAL_TOP_K = 2`).

### Input
- `query`: The user question string (e.g., `"What frameworks does the developer know?"`).
- `docs`: List of candidate `Document` objects returned by Hybrid Search.

### Output
A filtered list containing only the top 2 most relevant `Document` objects.

### Why Required in RAG Pipeline
Acts as the ultimate quality gate before sending context to the LLM. It eliminates irrelevant text chunks retrieved by earlier search stages, preventing prompt pollution and reducing LLM costs.

---

## 6. Real-World Reranking Impact Example

Imagine a user asks: *"What is the candidate's experience with FastAPI?"*

Suppose Hybrid Search retrieves 5 candidate chunks:
- **Chunk A**: *"Worked with Python, Django, and FastAPI to build REST microservices."*
- **Chunk B**: *"Extensive experience with FastAPI async routing and Pydantic validation."*
- **Chunk C**: *"Installed Python 3.11 and configured virtual environments."*
- **Chunk D**: *"FastAPI is a modern, fast web framework for building APIs."*

When passed through our Cross-Encoder reranker:
- **Chunk B Score**: `0.94` (Direct practical experience)
- **Chunk A Score**: `0.89` (Mentions FastAPI development)
- **Chunk D Score**: `0.32` (Generic definition of FastAPI)
- **Chunk C Score**: `0.05` (Unrelated Python setup)

Our reranker selects **Chunk B** and **Chunk A**, discarding Chunk D and Chunk C completely.

---

## 7. Key Takeaways for Developers

- **Two-Stage Retrieval**: Use vector/hybrid search for fast initial retrieval, then apply Cross-Encoder reranking for precision.
- **Cache Reranker Models**: Cache Cross-Encoder instances in memory using `@lru_cache` to avoid reload overhead.
- **Limit Context Window**: Slicing the top 2 reranked chunks keeps LLM prompts short, clean, and economical.

In our next article, we will examine **LLM Generation** and see how these top 2 reranked chunks are passed into Groq's Llama 3.3 model!
