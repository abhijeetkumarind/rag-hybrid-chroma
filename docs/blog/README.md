# Enterprise Hybrid RAG - 12-Part Standalone Technical Blog Series

Welcome to the **Enterprise Hybrid RAG (Retrieval-Augmented Generation)** technical blog series. Each article in this series is an in-depth, publishing-ready technical post (~850 words) designed for posting on platforms like **Medium**, **Dev.to**, and **Hashnode**, or for presenting to technical interviewers.

Every post explains a core concept in simple English, provides practical architectural insights, and analyzes real source code from our repository (`rag-hybrid-chroma`).

---

## 📚 Master Table of Contents

### [01. What is RAG? A Beginner's Guide to Retrieval-Augmented Generation](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/01_what_is_rag.md)
Explains Retrieval-Augmented Generation, why RAG is necessary for business data, the open-book vs closed-book exam analogy, and RAG vs standard LLM comparisons.

### [02. Understanding RAG Architecture: A Step-by-Step Execution Guide](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/02_rag_architecture.md)
Traces the complete multi-stage execution flow from user query input through hybrid retrieval, RRF fusion, Cross-Encoder reranking, and LLM answer generation.

### [03. Document Loading: Ingesting PDFs, DOCX, and Text Files into RAG](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/03_document_loading.md)
Covers multi-format document loading (`.pdf`, `.txt`, `.docx`, `.xlsx`), metadata extraction, and multi-threaded directory loading using LangChain document loaders.

### [04. Text Splitting: Chunking Strategies for Optimal Retrieval](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/04_text_splitting.md)
Explains context windows, character chunk size (`200`), sliding chunk overlap (`50`), boundary context preservation, and `RecursiveCharacterTextSplitter`.

### [05. Vector Embeddings: Turning Text into Mathematical Meaning](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/05_embeddings.md)
Demystifies high-dimensional vector spaces, semantic coordinate distances, normalized embeddings, and our open-source `sentence-transformers/all-MiniLM-L6-v2` model.

### [06. Vector Search: Similarity Retrieval with Chroma DB](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/06_vector_search.md)
Details local persistent vector databases using **Chroma DB**, cosine similarity metrics, Top-K selection (`VECTOR_TOP_K = 3`), and memory caching strategies.

### [07. Hybrid Search & Reciprocal Rank Fusion (RRF)](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/07_hybrid_search.md)
Explains why pure vector search fails on exact IDs and acronyms, how sparse **BM25** search works, and how **Reciprocal Rank Fusion (RRF with $k=60$)** merges results.

### [08. Precision Reranking with Cross-Encoders](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/08_reranking.md)
Compares Bi-Encoder vs Cross-Encoder architectures and inspects two-stage retrieval using `cross-encoder/ms-marco-TinyBERT-L-2-v2` to select the top 2 final chunks.

### [09. LLM Generation & Prompt Engineering](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/09_llm_generation.md)
Covers context injection, hallucination prevention, low temperature configuration (`0.2`), strict prompt guardrails, and Groq's high-speed `llama-3.3-70b-versatile` model.

### [10. Building the Complete End-to-End RAG Pipeline](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/10_complete_rag_pipeline.md)
Orchestrates all components using LangChain Expression Language (LCEL) pipes (`|`), async response streaming, and LRU function caching.

### [11. FastAPI Integration: Exposing RAG via High-Performance REST APIs](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/11_fastapi_integration.md)
Details REST API design, real-time token streaming with `StreamingResponse`, CORS middleware, and dynamic auto-indexing endpoints (`/upload_auto_index`).

### [12. Production RAG Best Practices & Engineering Guidelines](file:///d:/PROJECT/OWN/rag-hybrid-chroma/docs/blog/12_rag_best_practices.md)
Summarizes 8 production guidelines covering chunking, metadata, hybrid retrieval, Cross-Encoder reranking, prompt guardrails, evaluation triads, and JSON file logging.

---

## 🛠️ Project Tech Stack Reference

- **Language**: Python 3.11+
- **Orchestration**: LangChain & LangChain Expression Language (LCEL)
- **Vector DB**: Chroma DB (Local Disk Persistence at `./website_chroma_db`)
- **Embeddings**: SentenceTransformers (`sentence-transformers/all-MiniLM-L6-v2`)
- **Keyword Search**: BM25 (`rank_bm25` BM25Okapi)
- **Fusion Algorithm**: Reciprocal Rank Fusion (RRF with $k=60$)
- **Reranker**: Cross-Encoder (`cross-encoder/ms-marco-TinyBERT-L-2-v2`)
- **LLM Provider**: Groq LPU Cloud (`llama-3.3-70b-versatile`)
- **Web API**: FastAPI with Async `StreamingResponse`
- **Monitoring**: Structured JSON tracing (`app/monitoring/tracing.json`)
