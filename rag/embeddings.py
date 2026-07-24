import logging
from langchain_community.embeddings import HuggingFaceEmbeddings
from utils.config import EMBEDDINGS_MODEL_NAME

logger = logging.getLogger(__name__)

def get_embedding_model(model_name: str = EMBEDDINGS_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Initialize and return HuggingFace embeddings model.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        return embeddings
    except Exception as e:
        logger.error(f"Failed to load embedding model {model_name}: {e}")
        raise e
