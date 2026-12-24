from app.retrievers.hybrid import hybrid_search
from app.retrievers.reranker import rerank


def retrieve_documents(query: str):
    docs = hybrid_search(query)
    return rerank(query, docs)


def retrieve_context(query: str) -> str:
    docs = retrieve_documents(query)
    return "\n\n".join(doc.page_content for doc in docs)
