# 06. Vector Search: Similarity Retrieval with Chroma DB

Once document chunks are converted into numerical vector embeddings, they must be stored in a database optimized for high-speed mathematical search. Traditional relational databases (like PostgreSQL or MySQL) index text using exact characters or B-Trees, which cannot calculate multi-dimensional distances efficiently.

Instead, we use a specialized **Vector Database**. In this article, we will explore vector databases, explain similarity search metrics, and examine how our project utilizes **Chroma DB** to perform vector retrieval.

---

## 1. What is a Vector Database?

A **Vector Database** is a specialized storage engine designed to store, manage, and query high-dimensional vector embeddings alongside their original text and metadata.

Unlike traditional databases that query by exact matches (e.g., `WHERE age = 25`), a vector database queries by spatial distance (e.g., *"Find the 3 stored vectors closest to this query vector"*).

> **Technical Term**: *Chroma DB* — An open-source, developer-friendly vector database designed for AI applications that can run in-memory or persist locally to disk.

In our repository (`app/core/constants.py`), we persist Chroma DB locally to disk at `./website_chroma_db`. This ensures our vector index remains intact across application restarts without requiring external database servers.

---

## 2. Understanding Vector Similarity Search

When a user submits a question, the vector search process executes in three steps:

1. **Query Vectorization**: The question string is converted into a 384-dimensional vector using our embedding model.
2. **Distance Calculation**: The database calculates the mathematical distance between the question vector and every stored document chunk vector.
3. **Top-K Selection**: The database sorts all chunks by distance and returns the `K` nearest neighbors.

---

## 3. Mathematical Distance Metrics

Vector databases rely on one of three distance metrics to measure similarity:

### A. Cosine Similarity
Measures the cosine of the angle between two vectors regardless of their length.
- **Value Range**: -1.0 (opposite) to +1.0 (identical direction).
- **Best For**: Text embeddings, where direction represents topic meaning.

### B. Euclidean Distance (L2 Distance)
Measures the straight-line distance between two points in multi-dimensional space.
- **Best For**: Fixed-length normalized vectors.

### C. Dot Product
Calculates the sum of multiplying corresponding vector coordinates. When vectors are normalized, dot product equals cosine similarity and runs at lightning speed.

---

## 4. What is Top-K?

**Top-K** represents the maximum number of matching document chunks retrieved from the database.

- **If K is too large (e.g., K = 50)**: Retrieves irrelevant chunks that pollute the LLM prompt and increase cost.
- **If K is too small (e.g., K = 1)**: Might miss essential context needed to answer multi-part questions.
- **Our Configuration**: In `app/core/constants.py`, we define `VECTOR_TOP_K = 3`.

---

## 5. Practical Implementation: Vector Search Code

Let us inspect how our system builds and queries the Chroma vector database in `app/core/dependencies.py` and `app/retrievers/hybrid.py`.

### Code

```python
import os
from langchain_chroma import Chroma
from app.core.constants import DB_PATH, EMBEDDING_MODEL, VECTOR_TOP_K
from app.embeddings.factory import EmbeddingFactory

def search_vector_store(query: str):
    """
    Query persistent Chroma vector database for top K similar text chunks.
    """
    # 1. Initialize embedding model
    embeddings = EmbeddingFactory.create(
        "sentence-transformer",
        EMBEDDING_MODEL
    )

    # 2. Load persistent Chroma DB collection from disk path
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )

    # 3. Perform vector similarity search for top K results
    vector_results = vector_store.similarity_search(
        query=query,
        k=VECTOR_TOP_K,
    )

    return vector_results
```

---

## 6. Code Explanation & Breakdown

Let us analyze this code systematically:

### What the Code Does
1. Loads our `SentenceTransformerEmbedding` model instance.
2. Connects to the local Chroma DB directory stored at `./website_chroma_db`.
3. Embeds the input `query` string into a 384-dimensional vector automatically.
4. Performs similarity search across all stored vectors and returns the top 3 nearest `Document` objects (`VECTOR_TOP_K = 3`).

### Input
- `query`: A natural language user question string (e.g., `"What is the applicant's work experience?"`).
- `k`: Integer parameter set to 3.

### Output
A list of the top 3 matching LangChain `Document` objects containing `page_content` and metadata (`source`, `page`).

### Why Required in RAG Pipeline
Vector search acts as the primary semantic filter in RAG. It narrows down tens of thousands of stored chunks to the top 3 conceptually related paragraphs in milliseconds.

---

## 7. Vector Index Caching Strategy

Creating embedding models and connecting to vector stores repeatedly for every HTTP request adds latency. In `app/core/dependencies.py`, we optimize this using Python's `@lru_cache`:

```python
from functools import lru_cache

@lru_cache(maxsize=1)
def building_indexes():
    embeddings = get_embeddings()
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )
    # Extract stored document chunks for BM25 indexing
    data = vector_store.get(include=["documents", "metadatas"])
    chunks = [
        Document(page_content=doc, metadata=meta)
        for doc, meta in zip(data["documents"], data["metadatas"])
    ]
    return vector_store, bm25, chunks
```

By caching `vector_store` in memory, subsequent user queries execute instantly without reloading files from disk!

---

## 8. Key Takeaways for Developers

- **Local Persistence**: Chroma DB provides simple disk persistence without requiring complex cloud database clusters.
- **Normalize Vectors**: Always ensure your embedding model normalizes vectors for fast cosine distance calculation.
- **Cache Vector Store References**: Cache vector store connections in memory to prevent startup overhead on every API call.

In the next article, we will examine **Hybrid Search** and see how we combine vector search with BM25 keyword search!
