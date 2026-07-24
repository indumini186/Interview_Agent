import json
import re
import logging
from typing import Dict, Any, List, Union

logger = logging.getLogger(__name__)

def _clean_llm_json_string(text: str) -> str:
    """
    Remove markdown code block wrappers (```json ... ```) and whitespace.
    """
    if not text:
        return ""

    cleaned = text.strip()
    
    # Match content inside ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()
    
    return cleaned

def parse_json_from_llm(response_text: str) -> Dict[str, Any]:
    """
    Parse a JSON object dict from LLM response text.
    """
    cleaned = _clean_llm_json_string(response_text)
    
    # Find outer curly braces if extra text surrounds JSON
    brace_match = re.search(r"(\{[\s\S]*\})", cleaned)
    if brace_match:
        cleaned = brace_match.group(1)

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
        return {}
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON from LLM: {e}. Raw text: {response_text[:200]}")
        return {}

def parse_json_list_from_llm(response_text: str) -> List[Any]:
    """
    Parse a JSON list/array from LLM response text.
    """
    cleaned = _clean_llm_json_string(response_text)

    # Find outer square brackets if extra text surrounds JSON
    bracket_match = re.search(r"(\[[\s\S]*\])", cleaned)
    if bracket_match:
        cleaned = bracket_match.group(1)

    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
        return []
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON list from LLM: {e}. Raw text: {response_text[:200]}")
        return []
