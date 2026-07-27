from pathlib import Path
import logging

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
)


def load_files(file_paths):
    """
    Load documents using their full file paths.

    Supported:
    - PDF
    - TXT
    - DOCX
    - XLSX

    Returns:
        List[Document]
    """

    loader_map = {
        "pdf": PyPDFLoader,
        "txt": TextLoader,
        "docx": Docx2txtLoader,
        "xlsx": UnstructuredExcelLoader,
    }

    documents = []

    for file_path in file_paths:
        path = Path(file_path)

        if not path.exists():
            logging.error(f"File not found: {path}")
            continue

        ext = path.suffix.lower().replace(".", "")

        if ext not in loader_map:
            logging.error(f"Unsupported file type: {ext}")
            continue

        try:
            loader = loader_map[ext](str(path))
            loaded_docs = loader.load()

            documents.extend(loaded_docs)

            print(f"Loaded {len(loaded_docs)} documents from {path.name}")

        except Exception as e:
            logging.exception(f"Failed loading file {path}: {e}")
            continue

    return documents
    

def load_doc(directory_path, extensions=None):
    """
    Load multiple document types from a directory.

    Supported:
    - PDF
    - TXT
    - DOCX
    - XLSX

    Returns:
        List[Document]
    """

    path = Path(directory_path)

    if not path.exists():
        logging.error(f"Directory not found: {path}")
        return []

    if extensions is None:
        extensions = [
            "pdf",
            "txt",
            "docx",
            "xlsx"
        ]

    documents = []

    loader_map = {
        "pdf": PyPDFLoader,
        "txt": TextLoader,
        "docx": Docx2txtLoader,
        "xlsx": UnstructuredExcelLoader,
    }

    for ext in extensions:

        ext = ext.lower()

        if ext not in loader_map:
            logging.warning(f"Unsupported extension: {ext}")
            continue

        try:
            loader = DirectoryLoader(
                str(path),
                glob=f"**/*.{ext}",
                loader_cls=loader_map[ext],
                show_progress=True,
                use_multithreading=True,
            )

            docs = loader.load()

            print(f"{ext}: {len(docs)} documents loaded")

            documents.extend(docs)

        except Exception as e:
            logging.exception(
                f"Failed loading {ext} files: {e}"
            )
    
    print(" documents =========" , documents)

    print("=" * 50)
    print("Total documents:", len(documents))
    print("=" * 50)

    return documents