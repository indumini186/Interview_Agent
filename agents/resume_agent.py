import logging
from typing import Dict, Any, Optional
from models.groq_llm import invoke_groq
from utils.parser import parse_json_from_llm

logger = logging.getLogger(__name__)

RESUME_SYSTEM_PROMPT = """You are an expert HR Resume Analyst and Talent Acquisition Specialist.
Your task is to analyze candidate resume text thoroughly and extract ALL candidate details into a complete, structured JSON object.

Extraction Rules:
1. "name": Full name of candidate. Look near top of document.
2. "email": Email address.
3. "education": Extract all degrees, fields of study, universities, and graduation years.
4. "skills": Exhaustively extract ALL technical skills, tools, frameworks, programming languages, and soft skills listed anywhere in the resume.
5. "projects": Extract ALL key projects, titles, technologies used, and descriptions.
6. "experience": Extract ALL work experience / employment history entries including Job Titles, Company Names, Dates, and Bullet Points.
7. "certifications": Extract ALL professional certifications, licenses, and courses listed.
8. "profile_summary": A detailed 3-5 sentence summary synthesizing candidate experience, core strengths, and career highlights.

You MUST respond strictly with a single valid JSON object containing these exact keys:
{
    "name": "Candidate Full Name (or Candidate)",
    "email": "Candidate Email (or Not Provided)",
    "education": "Detailed Education Summary",
    "skills": ["Skill 1", "Skill 2", ...],
    "projects": ["Project 1 detail", "Project 2 detail"],
    "experience": ["Experience 1 detail", "Experience 2 detail"],
    "certifications": ["Cert 1", "Cert 2"],
    "profile_summary": "Comprehensive professional summary..."
}

Do not omit any section. Populate arrays completely. Do not wrap in extra markdown text.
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
