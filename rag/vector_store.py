import os
import logging
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from rag.embeddings import get_embedding_model
from utils.config import FAISS_INDEX_PATH

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """
    Manager for RAG Vector Database (FAISS & ChromaDB support).
    """

    def __init__(self, backend: str = "faiss", index_path: str = FAISS_INDEX_PATH):
        self.backend = backend.lower()
        self.index_path = index_path
        self.embeddings = get_embedding_model()
        self.store = None

    def load_index(self) -> bool:
        """
        Load an existing vector index from local disk.
        """
        try:
            if self.backend == "faiss":
                if os.path.exists(os.path.join(self.index_path, "index.faiss")) or os.path.exists(os.path.join(self.index_path, "index.pkl")):
                    self.store = FAISS.load_local(
                        self.index_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                    logger.info("Successfully loaded FAISS index from disk.")
                    return True
            logger.info(f"No existing {self.backend.upper()} vector index found on disk.")
            return False
        except Exception as e:
            logger.warning(f"Could not load vector store index: {e}")
            self.store = None
            return False

    def build_vector_store(self, documents: List[Document]) -> None:
        """
        Build a new vector index from documents and save to disk.
        """
        if not documents:
            logger.warning("No documents provided to build vector store.")
            return

        try:
            if self.backend == "faiss":
                self.store = FAISS.from_documents(documents, self.embeddings)
                os.makedirs(self.index_path, exist_ok=True)
                self.store.save_local(self.index_path)
                logger.info(f"Successfully built and saved FAISS vector store with {len(documents)} document chunks.")
        except Exception as e:
            logger.error(f"Error building vector store: {e}")

    def create_or_update_index(self, documents: List[Document]) -> None:
        """
        Alias for build_vector_store.
        """
        self.build_vector_store(documents)

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new document chunks to the active vector store.
        """
        if not documents:
            return

        if self.store is None:
            self.build_vector_store(documents)
        else:
            try:
                self.store.add_documents(documents)
                if self.backend == "faiss":
                    self.store.save_local(self.index_path)
                logger.info(f"Added {len(documents)} new chunks to vector store.")
            except Exception as e:
                logger.error(f"Failed to add documents to vector store: {e}")

    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        Perform vector similarity search for a text query.
        """
        if not self.store or not query:
            return []
        try:
            return self.store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error during vector similarity search: {e}")
            return []
