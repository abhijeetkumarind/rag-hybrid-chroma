# 10. Building the Complete End-to-End RAG Pipeline

In the previous articles of this series, we individually examined every building block of a modern RAG system: document loading, text splitting, vector embeddings, vector databases, hybrid search, Cross-Encoder reranking, and LLM prompt engineering.

Now, it is time to connect these isolated components into a single executable pipeline. In this article, we will trace the complete execution flow of our project using **LangChain Expression Language (LCEL)**.

---

## 1. End-to-End Execution Sequence

Here is the complete sequence of events triggered when a user asks a question:

```text
1. User Query Submitted ("What are the candidate's core skills?")
   │
   ▼
2. Hybrid Search Executed (app/retrievers/hybrid.py)
   ├── Vector Search (Chroma DB -> Top 3 chunks)
   └── BM25 Search (Keyword matches -> Top 3 chunks)
   │
   ▼
3. Reciprocal Rank Fusion (app/core/dependencies.py)
   └── Merges vector & keyword results into unified ranked list
   │
   ▼
4. Cross-Encoder Reranking (app/retrievers/reranker.py)
   └── Scores candidate pairs & selects Top 2 highest-scoring chunks
   │
   ▼
5. Context Formatting (app/prompts/retrieval.py)
   └── Joins top 2 chunk contents into clean context string
   │
   ▼
6. Prompt Composition (app/prompts/chat.py)
   └── Injects {context} and {query} into structured ChatPromptTemplate
   │
   ▼
7. LLM Inference (app/llm/groq.py)
   └── Groq Llama-3.3-70B model generates grounded response
   │
   ▼
8. Output Parsing & Real-Time Token Streaming (app/services/chat_service.py)
   └── StrOutputParser streams plain text tokens to client
```

---

## 2. Declarative Pipelines with LangChain Expression Language (LCEL)

In classic Python software engineering, connecting multiple functions requires writing nested procedural code with manual data passing.

LangChain simplifies this using **LCEL (LangChain Expression Language)**, which uses the Unix pipe operator (`|`) to compose runnable components declaratively:

```python
chain = component1 | component2 | component3
```

Data flows automatically from left to right: the output of `component1` becomes the input to `component2`, whose output becomes the input to `component3`.

---

## 3. Practical Implementation: Complete Pipeline Code

Let us inspect the complete pipeline implementation from `app/prompts/retrieval.py` and `app/services/chat_service.py`.

### Code

```python
from functools import lru_cache
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.retrievers.hybrid import hybrid_search
from app.retrievers.reranker import rerank
from app.prompts.chat import prompt
from app.llm.factory import LLM

def retrieve_context(query: str) -> str:
    """
    Step 1-4: Execute Hybrid Search, Reranking, and Context Formatting.
    """
    # Perform hybrid vector + BM25 search
    docs = hybrid_search(query)
    
    # Rerank candidates using CrossEncoder (Top 2)
    docs = rerank(query, docs)
    
    # Join top 2 chunk text contents with double newlines
    return '\n\n'.join(doc.page_content for doc in docs)

@lru_cache(maxsize=1)
def get_chain():
    """
    Construct the complete end-to-end RAG chain using LCEL.
    """
    # Create LLM instance via factory (Groq Llama-3.3-70B)
    llm = LLM.create("groq")

    # Construct declarative LCEL execution graph
    return (
        {
            "context": RunnablePassthrough() | retrieve_context,
            "query": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

async def stream_chat(query: str):
    """
    Asynchronously stream generated response tokens for a user query.
    """
    chain = get_chain()

    # Asynchronously stream response tokens as they generate
    async for chunk in chain.astream(query):
        yield str(chunk)
```

---

## 4. Code Explanation & Breakdown

Let us analyze this code systematically:

### Step 1: `retrieve_context(query)`
When invoked with a user question string, `retrieve_context` executes the retrieval pipeline:
1. Calls `hybrid_search(query)` to run parallel Chroma DB and BM25 queries.
2. Calls `rerank(query, docs)` to score candidates via Cross-Encoder and pick the top 2.
3. Formats chunk texts into a single string.

### Step 2: LCEL Chain Structure in `get_chain()`
The dictionary construct `{ "context": ..., "query": ... }` prepares the input variables required by `prompt`:
- `"context"`: Takes the user query, passes it through `RunnablePassthrough()`, and pipes it into `retrieve_context`.
- `"query"`: Takes the raw user query directly via `RunnablePassthrough()`.

Once the dictionary builds `{"context": "...", "query": "..."}`, it pipes data to:
1. `prompt`: Injects context and query into the template string.
2. `llm`: Sends formatted prompt payload to Groq's Llama-3.3 model.
3. `StrOutputParser()`: Parses model message objects into raw string tokens.

### Step 3: `stream_chat(query)`
Uses `chain.astream(query)` to stream generated tokens asynchronously back to callers without waiting for the full response to finish.

### Input
A user question string (e.g., `"What machine learning models are used in this codebase?"`).

### Output
An async generator yielding string token chunks in real-time (e.g., `"The"`, `" project"`, `" uses"`, `" SentenceTransformers"`).

### Why Required in RAG Pipeline
This module serves as the central orchestration core of the application. It brings together retrieval, reranking, prompts, LLMs, and streaming into a unified execution flow.

---

## 5. Performance Optimization: Function Caching

Notice the use of `@lru_cache(maxsize=1)` decorator above `get_chain()`:

```python
@lru_cache(maxsize=1)
def get_chain():
    llm = LLM.create("groq")
    ...
```

Instantiating LLM clients and prompt templates on every incoming API request creates unnecessary object creation overhead. By caching `get_chain()`, the execution graph is compiled once and reused across all subsequent user requests.

---

## 6. Key Takeaways for Developers

- **LCEL Composition**: Use LangChain Expression Language to build clean, readable execution graphs.
- **Async Streaming**: Always design your pipeline for streaming output using `.astream()` to deliver low latency to users.
- **Cache Execution Graphs**: Cache your compiled chain using `@lru_cache` to eliminate setup overhead per request.

In the next article, we will inspect **FastAPI Integration** to see how this pipeline is exposed over HTTP REST endpoints!
