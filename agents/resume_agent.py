import logging
from typing import Dict, Any, Optional
from models.groq_llm import invoke_groq
from utils.parser import parse_json_from_llm

logger = logging.getLogger(__name__)

RESUME_SYSTEM_PROMPT = """
You are an expert HR Resume Analyst and Talent Acquisition Specialist.
Your task is to analyze candidate resume text and extract structured candidate profile data.

You MUST respond strictly with a single valid JSON object with the exact keys:
{
    "name": "Candidate Full Name (or Candidate)",
    "email": "Candidate Email (or Not Provided)",
    "education": "Degree, Major, Institution details",
    "skills": ["Skill 1", "Skill 2", ...],
    "projects": ["Project 1 summary", "Project 2 summary"],
    "experience": ["Experience 1 summary", "Experience 2 summary"],
    "certifications": ["Certification 1", "Certification 2"],
    "profile_summary": "Comprehensive 3-4 sentence professional summary of candidate background."
}

Ensure all JSON arrays are properly populated with strings.
Do not include markdown formatting outside the JSON block.
"""

def analyze_resume(resume_text: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Agent 1: Resume Analyzer
    Extracts structured candidate profile details from raw resume text using LLM.
    """
    if not resume_text or not resume_text.strip():
        logger.warning("Empty resume text passed to Resume Analyzer.")
        return {
            "name": "Candidate",
            "email": "Not Provided",
            "education": "Not Specified",
            "skills": ["General Communication", "Problem Solving"],
            "projects": [],
            "experience": [],
            "certifications": [],
            "profile_summary": "No resume provided. Generic candidate profile assumed."
        }

    prompt = f"""
Analyze the following resume text and extract all candidate details into the required JSON format:

=== RESUME TEXT ===
{resume_text}
===================
"""

    try:
        response_text = invoke_groq(
            prompt=prompt,
            system_prompt=RESUME_SYSTEM_PROMPT,
            api_key=api_key,
            temperature=0.2
        )
        parsed = parse_json_from_llm(response_text)
        
        # Ensure default values for missing keys
        parsed.setdefault("name", "Candidate")
        parsed.setdefault("email", "Not Provided")
        parsed.setdefault("education", "Not Specified")
        parsed.setdefault("skills", [])
        parsed.setdefault("projects", [])
        parsed.setdefault("experience", [])
        parsed.setdefault("certifications", [])
        parsed.setdefault("profile_summary", "Professional background based on resume.")

        return parsed
    except Exception as e:
        logger.error(f"Error in Resume Analyzer Agent: {e}")
        return {
            "name": "Candidate",
            "email": "Not Provided",
            "education": "Error Extracting",
            "skills": ["Software Engineering", "Problem Solving"],
            "projects": [],
            "experience": [],
            "certifications": [],
            "profile_summary": f"Resume analysis encountered an issue: {str(e)}"
        }
