# 03. Document Loading: Ingesting PDFs, DOCX, and Text Files into RAG

Before a Retrieval-Augmented Generation (RAG) system can answer questions about your business, it must first read and extract plain text from your source files. This foundational step is known as **Document Loading**.

In this article, we will explain how document loading works, why it is critical for building RAG applications, and how our project handles multi-format file ingestion using LangChain document loaders.

---

## 1. What is Document Loading?

**Document Loading** is the process of reading unstructured files stored on disk — such as PDF documents, Word files, text files, and Excel spreadsheets — and converting their contents into structured data objects inside your application.

When a user uploads a resume, a product manual, or a company policy document, the computer cannot search binary file bytes directly. A document loader parses the internal binary structure of the file, strips away non-text elements, and extracts raw text characters along with key metadata.

> **Technical Term**: *Metadata* — Key-value data paired with extracted text (such as file source path, file name, creation date, or page number) that describes where the text came from.

---

## 2. Why Document Loading is Required in RAG

Document loading serves three primary functions in a production RAG pipeline:

1. **Format Normalization**: In enterprise settings, data comes in various file extensions (`.pdf`, `.docx`, `.txt`, `.xlsx`). Document loading converts all these different file formats into a single unified `Document` object structure.
2. **Metadata Tracking**: Keeping track of which file and page number a paragraph came from allows RAG applications to provide source citations back to the user.
3. **Data Preparation**: Document loaders prepare raw text strings so they can be passed down to text splitters, embedding generators, and vector databases.

Without a robust document loading layer, your RAG pipeline cannot ingest or process enterprise documents.

---

## 3. Supported File Types in Our Architecture

In our repository (`app/ingestion/loaders.py`), we support four major enterprise file types:

- **PDF Files (`.pdf`)**: Parsed using `PyPDFLoader`, extracting page contents and page number metadata.
- **Text Files (`.txt`)**: Parsed using `TextLoader`, reading plain text content directly.
- **Word Documents (`.docx`)**: Parsed using `Docx2txtLoader`, extracting structured text from Microsoft Word documents.
- **Excel Files (`.xlsx`)**: Parsed using `UnstructuredExcelLoader`, converting table rows into text representations.

---

## 4. Practical Implementation: Multi-File Ingestion Code

Let us examine the exact implementation from our project's document ingestion module.

### Code

```python
from pathlib import Path
import logging
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
)

def load_files(file_paths):
    """
    Load documents from a list of file paths.
    
    Supported file extensions: PDF, TXT, DOCX, XLSX
    Returns a list of LangChain Document objects.
    """
    # Map file extensions to their corresponding loader classes
    loader_map = {
        "pdf": PyPDFLoader,
        "txt": TextLoader,
        "docx": Docx2txtLoader,
        "xlsx": UnstructuredExcelLoader,
    }

    documents = []

    for file_path in file_paths:
        path = Path(file_path)

        # Check if file exists on disk
        if not path.exists():
            logging.error(f"File not found: {path}")
            continue

        # Extract file extension without dot
        ext = path.suffix.lower().replace(".", "")

        if ext not in loader_map:
            logging.error(f"Unsupported file type: {ext}")
            continue

        try:
            # Instantiate loader and extract text content
            loader = loader_map[ext](str(path))
            loaded_docs = loader.load()

            documents.extend(loaded_docs)
            print(f"Successfully loaded {len(loaded_docs)} document pages from {path.name}")

        except Exception as e:
            logging.exception(f"Failed loading file {path}: {e}")
            continue

    return documents
```

---

## 5. Code Explanation & Breakdown

Let us analyze this code systematically:

### What the Code Does
The `load_files` function takes a list of file paths from disk, checks if each file exists, identifies its file extension, selects the correct LangChain document loader class from `loader_map`, extracts all readable text pages, and aggregates them into a single list of `Document` objects.

### Input
A Python list of file path strings representing documents saved in our uploads folder.
- **Example Input**: `["uploads/resume_101.pdf", "uploads/policy.docx"]`

### Output
A list of LangChain `Document` objects. Each `Document` contains two main properties:
- `page_content`: The extracted text string from that page or file.
- `metadata`: A dictionary containing metadata such as `{'source': 'uploads/resume_101.pdf', 'page': 0}`.

### Why Required in RAG Pipeline
This code bridges raw operating system files and our Python RAG pipeline. It handles file validation and error handling so that corrupted or unsupported file types do not crash the application during indexing.

---

## 6. Directory Loading Strategy

In addition to individual file loading, our project (`app/ingestion/loaders.py`) also includes a `load_doc` function using LangChain's `DirectoryLoader`. This allows the system to recursively scan an entire directory (such as `./uploads`) upon application startup:

```python
loader = DirectoryLoader(
    str(path),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    use_multithreading=True
)
```

By enabling `use_multithreading=True`, large batches of documents are processed across multiple CPU cores simultaneously, drastically speeding up database creation.

---

## 7. Key Takeaways for Developers

- **Format Flexibility**: Always use a loader mapping pattern to support multiple document formats seamlessly.
- **Robust Error Handling**: Handle missing files and unsupported extensions gracefully so one bad file does not break batch processing.
- **Metadata Importance**: Always retain file path and page metadata during loading for source provenance.

In the next article, we will explore **Text Splitting** to understand how these loaded document objects are chunked into smaller pieces!
