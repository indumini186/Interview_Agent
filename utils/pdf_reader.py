import io
import logging
from typing import Union
from pypdf import PdfReader

logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_source: Union[str, bytes, io.BytesIO]) -> str:
    """
    Extract raw text from a PDF file given a file path, bytes, or file-like stream object.
    Supports multi-page extraction, layout-aware parsing, and stream rewinding.
    """
    text = ""
    try:
        # Handle file-like object stream rewinding
        if hasattr(pdf_source, "seek"):
            try:
                pdf_source.seek(0)
            except Exception:
                pass

        if isinstance(pdf_source, str):
            reader = PdfReader(pdf_source)
        elif isinstance(pdf_source, bytes):
            reader = PdfReader(io.BytesIO(pdf_source))
        elif hasattr(pdf_source, "read"):
            content = pdf_source.read()
            if hasattr(pdf_source, "seek"):
                try:
                    pdf_source.seek(0)
                except Exception:
                    pass
            reader = PdfReader(io.BytesIO(content) if isinstance(content, bytes) else pdf_source)
        else:
            reader = PdfReader(pdf_source)

        pages_text = []
        for i, page in enumerate(reader.pages):
            # Try standard extraction
            extracted = page.extract_text()
            
            # If standard extraction returns very sparse text, try layout mode
            if not extracted or len(extracted.strip()) < 30:
                try:
                    extracted_layout = page.extract_text(extraction_mode="layout")
                    if extracted_layout and len(extracted_layout.strip()) > len(extracted or ""):
                        extracted = extracted_layout
                except Exception:
                    pass

            if extracted:
                pages_text.append(extracted.strip())

        text = "\n\n".join(pages_text)

    except Exception as e:
        logger.error(f"Failed to extract text from PDF: {e}")
        return f"Error reading PDF content: {str(e)}"

    return text.strip()
