# 04. Text Splitting: Chunking Strategies for Optimal Retrieval

Once documents are loaded into your system as raw text, you cannot simply feed an entire 50-page PDF into a vector database or LLM prompt. You must first break the document down into smaller, self-contained paragraphs called **chunks**.

In this article, we will examine **Text Splitting**, explain key parameters like chunk size and chunk overlap, and inspect how our project implements recursive text splitting.

---

## 1. Why Large Documents Must Be Split

Feeding long documents directly into an AI system leads to three major problems:

### A. LLM Context Window Limits
Language models have maximum limits on how many text tokens they can process at once. Passing a massive 10,000-word document will exceed context limits or incur high API costs.

### B. Diluted Vector Search Accuracy
Vector search works best when text chunks focus on a single specific idea or topic. If a chunk contains 10 different unrelated topics, its embedding vector becomes a diluted average, making it harder to match specific user questions.

### C. The "Lost in the Middle" Problem
Research shows that language models pay close attention to text at the very beginning and very end of a prompt, but frequently overlook details buried in the middle of long contexts. Small chunks keep the context focused and relevant.

> **Technical Term**: *Token* — A basic unit of text (roughly 3/4 of a word) processed by AI models.

---

## 2. Key Chunking Concepts: Chunk Size & Chunk Overlap

When configuring a text splitter, two parameters dictate performance:

### Chunk Size
**Chunk Size** is the maximum number of characters (or tokens) contained within a single text block.
- **Too Large (e.g., 2000 characters)**: Contains too much noisy, irrelevant text.
- **Too Small (e.g., 20 characters)**: Cuts phrases in half, destroying meaningful context.
- **Our Configuration**: In `app/core/constants.py`, we set `CHUNK_SIZE = 200` characters for high-precision paragraph matching.

### Chunk Overlap
**Chunk Overlap** is the number of characters shared between two adjacent consecutive chunks.
- **Why Overlap Matters**: If a critical sentence happens to span across the boundary of Chunk 1 and Chunk 2, a splitter without overlap would cut the sentence in half, ruining its meaning. Overlap ensures boundary sentences remain intact in at least one chunk.
- **Our Configuration**: In `app/core/constants.py`, we set `CHUNK_OVERLAP = 50` characters.

---

## 3. A Simple Practical Example

Imagine we have the following 300-character source text:

> *"Python is a high-level programming language known for readability. It supports multiple paradigms including object-oriented and functional programming. Developers use Python for web development, data science, and artificial intelligence applications across modern enterprises worldwide."*

If we split this text with **Chunk Size = 150** and **Chunk Overlap = 40**:

- **Chunk 1**: *"Python is a high-level programming language known for readability. It supports multiple paradigms including object-oriented and functional"* (145 chars)
- **Chunk 2**: *"including object-oriented and functional programming. Developers use Python for web development, data science, and artificial intelligence"* (148 chars)

Notice how the phrase *"including object-oriented and functional"* appears at the end of Chunk 1 and the beginning of Chunk 2. This shared overlap guarantees no semantic context is lost.

---

## 4. Practical Implementation: Text Splitting Code

Let us look at how our project implements text chunking in `app/ingestion/chunkers/index.py`.

### Code

```python
from app.core.constants import CHUNK_OVERLAP, CHUNK_SIZE
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(docs):
    """
    Split loaded document objects into smaller overlapping chunks.
    
    Uses RecursiveCharacterTextSplitter with constants:
    CHUNK_SIZE = 200
    CHUNK_OVERLAP = 50
    """
    # Instantiate recursive text splitter with project constants
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Split list of Document objects into smaller chunk Documents
    return splitter.split_documents(docs)
```

---

## 5. Code Explanation & Breakdown

Let us analyze this implementation step by step:

### What the Code Does
The `chunk_documents` function takes a list of full `Document` objects and uses LangChain's `RecursiveCharacterTextSplitter` to divide their `page_content` into small 200-character chunks with a 50-character sliding overlap window.

### Why "Recursive" Splitting?
Unlike naive character splitters that hard-cut text at exact index numbers, a **Recursive Character Text Splitter** tries a sequence of natural natural separators in order:
1. Double newlines (`\n\n`) -> Paragraph breaks
2. Single newlines (`\n`) -> Sentence breaks
3. Spaces (` `) -> Word breaks
4. Empty strings (`""`) -> Character breaks

It attempts to keep paragraphs and sentences together as long as possible before falling back to smaller separators.

### Input
A list of full-length `Document` objects output by our document loader.

### Output
A larger list of smaller `Document` objects, where each object's `page_content` is capped at 200 characters and retains the original document metadata.

### Why Required in RAG Pipeline
Text chunking transforms long documents into standardized units of text suitable for embedding generation and vector database indexing.

---

## 6. Advanced Concept: Semantic Chunking

In addition to character-based chunking, our repository (`app/ingestion/chunkers/index.py`) also includes experimental **Semantic Chunking** using `SemanticChunker`:

```python
from langchain_experimental.text_splitter import SemanticChunker

def semantic_chunks(docs):
    embedding = get_embedding()
    splitter = SemanticChunker(
        embeddings=embedding,
        breakpoint_threshold_type="percentile"
    )
    return splitter.create_documents([docs])
```

Semantic chunking calculates sentence embeddings on the fly and splits text only when it detects a major shift in semantic meaning between consecutive sentences.

---

## 7. Key Takeaways for Developers

- **Balance Size**: Choose chunk sizes based on your domain. Technical manuals benefit from small chunks (200–400 chars), while story narratives require larger chunks (500–1000 chars).
- **Always Include Overlap**: Set chunk overlap to 10%–25% of your chunk size to preserve boundary context.
- **Use Recursive Splitters**: Always prefer recursive splitting over fixed-character cutting to avoid splitting words in half.

In our next article, we will examine **Embeddings** to see how these text chunks are transformed into mathematical vectors!
