import logging
from typing import Dict, Any, List, Optional
from models.groq_llm import invoke_groq
from utils.parser import parse_json_list_from_llm, parse_json_from_llm
from utils.config import QUESTION_DISTRIBUTION

logger = logging.getLogger(__name__)

QUESTION_GEN_SYSTEM_PROMPT = """
You are a Lead Tech Interviewer and Hiring Manager.
Your job is to generate highly personalized, realistic interview questions tailored to:
1. Candidate Resume Profile
2. Targeted Job Role
3. Selected Experience Level
4. Selected Interview Difficulty
5. Knowledge Base reference guides (RAG Context)

You MUST generate EXACTLY 12 questions matching the required category distribution:
- 5 Technical Questions
- 3 HR Questions
- 2 Behavioral Questions
- 2 Scenario Questions

Return a valid JSON array of objects with the following format:
[
  {
    "id": 1,
    "category": "Technical",
    "question": "Question text here...",
    "expected_key_points": ["Point 1", "Point 2", "Point 3"]
  },
  ...
]

Do not return anything outside the JSON array.
"""

def generate_interview_questions(
    candidate_profile: Dict[str, Any],
    job_role: str,
    experience_level: str,
    difficulty: str,
    rag_context: str = "",
    api_key: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Agent 2: Interview Question Generator
    Generates 12 categorized questions combining candidate profile, target role, difficulty, and RAG knowledge.
    """
    skills_str = ", ".join(candidate_profile.get("skills", ["General"]))
    summary_str = candidate_profile.get("profile_summary", "")

    prompt = f"""
Generate 12 personalized interview questions for the following scenario:

Target Job Role: {job_role}
Experience Level: {experience_level}
Interview Difficulty: {difficulty}

Candidate Profile Summary:
{summary_str}

Candidate Key Skills:
{skills_str}

=== RAG KNOWLEDGE BASE REFERENCE CONTEXT ===
{rag_context}
============================================

Category Distribution Required:
- Technical Questions: 5 questions
- HR Questions: 3 questions
- Behavioral Questions: 2 questions (emphasizing STAR method)
- Scenario Questions: 2 questions (real-world problem solving)

Return JSON array of 12 questions with fields: "id", "category", "question", "expected_key_points".
"""

    try:
        response_text = invoke_groq(
            prompt=prompt,
            system_prompt=QUESTION_GEN_SYSTEM_PROMPT,
            api_key=api_key,
            temperature=0.3
        )
        
        questions = parse_json_list_from_llm(response_text)

        # Fallback if list parse returned dictionary or failed
        if not isinstance(questions, list) or len(questions) == 0:
            dict_fallback = parse_json_from_llm(response_text)
            if "questions" in dict_fallback and isinstance(dict_fallback["questions"], list):
                questions = dict_fallback["questions"]

        # Final sanity check: Ensure list format and correct structure
        formatted_questions = []
        for idx, q in enumerate(questions, 1):
            if isinstance(q, dict):
                formatted_questions.append({
                    "id": idx,
                    "category": q.get("category", "Technical" if idx <= 5 else "HR"),
                    "question": q.get("question", f"Sample question {idx} for {job_role}"),
                    "expected_key_points": q.get("expected_key_points", ["Clarity", "Depth", "Examples"])
                })

        # If LLM generated fewer than expected, pad defaults
        if len(formatted_questions) < 12:
            logger.warning(f"Generated {len(formatted_questions)} questions; padding to 12.")
            defaults = [
                ("Technical", f"Explain core concepts of {skills_str.split(',')[0] if skills_str else job_role} and how you apply them."),
                ("HR", "What motivates you to excel in this role?"),
                ("Behavioral", "Describe a time when you solved a difficult deadline challenge using the STAR method."),
                ("Scenario", "How would you handle a sudden system breakdown or shifting requirements?")
            ]
            while len(formatted_questions) < 12:
                idx = len(formatted_questions) + 1
                cat, text = defaults[idx % len(defaults)]
                formatted_questions.append({
                    "id": idx,
                    "category": cat,
                    "question": text,
                    "expected_key_points": ["Structure", "Relevance", "Clarity"]
                })

        return formatted_questions
    except Exception as e:
        logger.error(f"Error generating interview questions: {e}")
        # Provide clean fallback questions
        return [
            {"id": 1, "category": "Technical", "question": f"Explain your approach to system architecture in {job_role}.", "expected_key_points": ["Architecture", "Scalability"]},
            {"id": 2, "category": "Technical", "question": f"What are the most essential tools in your daily {job_role} workflow?", "expected_key_points": ["Tools", "Best Practices"]},
            {"id": 3, "category": "Technical", "question": "How do you optimize performance and debug issues in production?", "expected_key_points": ["Debugging", "Profiling"]},
            {"id": 4, "category": "Technical", "question": "How do you ensure data integrity and security in your projects?", "expected_key_points": ["Security", "Validation"]},
            {"id": 5, "category": "Technical", "question": "Explain a complex technical project you completed recently.", "expected_key_points": ["Scope", "Implementation"]},
            {"id": 6, "category": "HR", "question": "Why are you interested in this position?", "expected_key_points": ["Motivation", "Role Alignment"]},
            {"id": 7, "category": "HR", "question": "Where do you see your career in 3 to 5 years?", "expected_key_points": ["Growth", "Vision"]},
            {"id": 8, "category": "HR", "question": "How do you prioritize competing deadlines under pressure?", "expected_key_points": ["Time Management", "Prioritization"]},
            {"id": 9, "category": "Behavioral", "question": "Describe a conflict with a team member and how you resolved it (STAR method).", "expected_key_points": ["Situation", "Task", "Action", "Result"]},
            {"id": 10, "category": "Behavioral", "question": "Give an example of a failure or setback you experienced and what you learned.", "expected_key_points": ["Resilience", "Self-Reflection"]},
            {"id": 11, "category": "Scenario", "question": "Suppose client requirements change halfway through a sprint. How do you adapt?", "expected_key_points": ["Agility", "Communication"]},
            {"id": 12, "category": "Scenario", "question": "How would you handle receiving vague requirements for a critical feature?", "expected_key_points": ["Clarification", "Stakeholder Engagement"]}
        ]
