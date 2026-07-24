import logging
from typing import List
from langchain_core.documents import Document
from rag.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

class RAGRetriever:
    """
    Retriever helper for obtaining context from RAG Vector Store.
    """

    def __init__(self, vector_store_manager: VectorStoreManager):
        self.vsm = vector_store_manager

    def search_knowledge_base(self, query: str, top_k: int = 3) -> List[Document]:
        """
        Search vector store for relevant document chunks matching query.
        """
        if not query or not query.strip():
            return []
        return self.vsm.similarity_search(query, k=top_k)

    def get_formatted_context(self, query: str, top_k: int = 3) -> str:
        """
        Search knowledge base and return combined formatted context string for LLM prompts.
        """
        docs = self.search_knowledge_base(query, top_k=top_k)
        if not docs:
            return "No specific reference guide context found in Knowledge Base."

        context_parts = []
        for idx, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Knowledge Base")
            context_parts.append(f"--- Reference Document {idx} ({source}) ---\n{doc.page_content}")

        return "\n\n".join(context_parts)
