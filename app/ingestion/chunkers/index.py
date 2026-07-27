from app.core.constants import CHUNK_OVERLAP, CHUNK_SIZE
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.embeddings.factory import EmbeddingFactory
from functools import lru_cache
from app.core.constants import EMBEDDING_MODEL
def chunk_documents(docs):
  splitter = RecursiveCharacterTextSplitter(
      chunk_size=CHUNK_SIZE,
      chunk_overlap=CHUNK_OVERLAP
  )
  return splitter.split_documents(docs)


@lru_cache(maxsize=1)
def get_embedding():
  return EmbeddingFactory.create("sentence-transformer" , EMBEDDING_MODEL)

def semantic_chunks(docs):
  embedding = get_embedding()
  splitter =SemanticChunker(
    embeddings=embedding,
    breakpoint_threshold_type="percentile"
  )
  chunks = splitter.create_documents([docs])
  return chunks