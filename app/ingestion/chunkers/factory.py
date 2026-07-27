from .base import BaseChunk
from .index import chunk_documents , semantic_chunks

class ChunkFactory(BaseChunk):
    @staticmethod
    def create(provided, docs):
        if provided == 'semantic':
            return semantic_chunks(docs)
        if provided == 'sentence':
            return chunk_documents(docs)


 