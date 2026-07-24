import os
import logging
from typing import List, Union
from langchain_core.documents import Document
from utils.pdf_reader import extract_text_from_pdf

logger = logging.getLogger(__name__)

def load_pdf_as_document(file_source: Union[str, bytes], filename: str = "document.pdf") -> List[Document]:
    """
    Extract text from a PDF source and return it as a list of LangChain Document objects.
    """
    text = extract_text_from_pdf(file_source)
    if not text.strip():
        logger.warning(f"No text extracted from PDF: {filename}")
        return []

    doc = Document(
        page_content=text,
        metadata={"source": filename}
    )
    return [doc]

def load_directory_pdfs(directory_path: str) -> List[Document]:
    """
    Load all PDF documents from a specified directory.
    """
    all_documents = []
    if not os.path.exists(directory_path):
        logger.warning(f"Knowledge base directory does not exist: {directory_path}")
        return all_documents

    for fname in os.listdir(directory_path):
        if fname.lower().endswith(".pdf"):
            full_path = os.path.join(directory_path, fname)
            docs = load_pdf_as_document(full_path, filename=fname)
            all_documents.extend(docs)

    return all_documents
