import io
import logging
from typing import Union
from pypdf import PdfReader

logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_source: Union[str, bytes, io.BytesIO]) -> str:
    """
    Extract raw text from a PDF file given a file path, bytes, or file-like stream object.
    
    Args:
        pdf_source: File path string, raw bytes, or BytesIO stream.
        
    Returns:
        Extracted text as a single concatenated string.
    """
    text = ""
    try:
        if isinstance(pdf_source, str):
            reader = PdfReader(pdf_source)
        elif isinstance(pdf_source, bytes):
            reader = PdfReader(io.BytesIO(pdf_source))
        elif hasattr(pdf_source, "read"):
            content = pdf_source.read()
            if isinstance(pdf_source, io.BytesIO):
                pdf_source.seek(0)
            reader = PdfReader(io.BytesIO(content) if isinstance(content, bytes) else pdf_source)
        else:
            reader = PdfReader(pdf_source)

        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"

    except Exception as e:
        logger.error(f"Failed to extract text from PDF: {e}")
        return f"Error reading PDF content: {str(e)}"

    return text.strip()
