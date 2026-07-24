import logging
from typing import Dict, Any, List, Optional
from models.groq_llm import invoke_groq
from utils.parser import parse_json_from_llm

logger = logging.getLogger(__name__)

LEARNING_COACH_SYSTEM_PROMPT = """
You are an Executive Tech Career Coach and Learning Path Architect.
Your task is to analyze candidate evaluation results and generate an actionable, personalized learning roadmap and interview preparation guide.

You MUST respond strictly with a single valid JSON object with the exact format:
{
    "weak_skills": ["Skill/Topic 1", "Skill/Topic 2"],
    "topics_to_revise": ["Topic 1", "Topic 2", "Topic 3"],
    "recommended_practice_questions": ["Practice Question 1", "Practice Question 2"],
    "daily_learning_plan": [
        {"day": 1, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 2, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 3, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 4, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 5, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 6, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]},
        {"day": 7, "focus": "Topic/Task Focus", "action_items": ["Action 1", "Action 2"]}
    ],
    "weekly_preparation_plan": [
        {"week": 1, "goal": "Core Technical Mastery", "activities": ["Activity 1", "Activity 2"]},
        {"week": 2, "goal": "Behavioral & STAR Method Polish", "activities": ["Activity 1", "Activity 2"]},
        {"week": 3, "goal": "System & Scenario Drills", "activities": ["Activity 1", "Activity 2"]},
        {"week": 4, "goal": "Full Mock Interviews & Final Polish", "activities": ["Activity 1", "Activity 2"]}
    ],
    "confidence_improvement_tips": ["Tip 1", "Tip 2"],
    "behavioral_advice": ["Advice 1", "Advice 2"],
    "technical_learning_roadmap": ["Stage 1: Fundamentals", "Stage 2: Advanced Design", "Stage 3: Hands-on Practice"],
    "recommended_resources": ["Resource 1 (from KB)", "Resource 2 (from KB)"]
}
"""

def generate_learning_roadmap(
    evaluation_results: Dict[str, Any],
    candidate_profile: Dict[str, Any],
    job_role: str,
    rag_resources_context: str = "",
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Agent 4: Learning Coach
    Analyzes evaluation feedback and builds a 7-day daily plan, 4-week prep strategy, and RAG recommended resources.
    """
    scores_str = f"Overall: {evaluation_results.get('overall_score', 0)}, Tech: {evaluation_results.get('technical_accuracy', 0)}, STAR: {evaluation_results.get('star_method_score', 0)}"
    weaknesses = evaluation_results.get("weaknesses", [])
    missing_points = evaluation_results.get("missing_points", [])

    prompt = f"""
Create a highly personalized Learning Roadmap and Interview Preparation Guide for candidate applying for {job_role}.

Candidate Score Snapshot: {scores_str}
Candidate Identified Weaknesses: {", ".join(weaknesses)}
Missing Key Concepts: {", ".join(missing_points)}

=== RAG KNOWLEDGE BASE RECOMMENDED CONTENT ===
{rag_resources_context}
==============================================

Task:
Generate a structured JSON output with weak skills, 7-day daily learning plan, 4-week preparation strategy, behavioral/confidence advice, and RAG recommended study resources.
"""

    try:
        response_text = invoke_groq(
            prompt=prompt,
            system_prompt=LEARNING_COACH_SYSTEM_PROMPT,
            api_key=api_key,
            temperature=0.3
        )
        
        roadmap = parse_json_from_llm(response_text)

        # Defaults if parsing partially missed
        roadmap.setdefault("weak_skills", ["Domain fundamentals", "STAR method structure"])
        roadmap.setdefault("topics_to_revise", [f"Core {job_role} principles", "Behavioral story bank", "System design basics"])
        roadmap.setdefault("recommended_practice_questions", [f"Practice technical questions for {job_role}", "Practice STAR behavioral scenarios"])
        roadmap.setdefault("daily_learning_plan", [
            {"day": i, "focus": f"Day {i} Focus", "action_items": ["Review core concepts", "Practice 2 mock questions"]}
            for i in range(1, 8)
        ])
        roadmap.setdefault("weekly_preparation_plan", [
            {"week": 1, "goal": "Foundation & Technical Depth", "activities": ["Review concepts", "Code practice"]},
            {"week": 2, "goal": "STAR Method & Behavioral Stories", "activities": ["Draft 5 STAR stories", "Practice aloud"]},
            {"week": 3, "goal": "Scenario & System Design", "activities": ["Practice trade-off discussions", "Review architecture patterns"]},
            {"week": 4, "goal": "Mock Interviews & Refinement", "activities": ["Timed mock interviews", "Final review"]}
        ])
        roadmap.setdefault("confidence_improvement_tips", ["Practice responses out loud in front of a mirror or recording app", "Pace your speech and take a brief breath before answering"])
        roadmap.setdefault("behavioral_advice", ["Structure answers clearly: Situation -> Task -> Action -> Result", "Highlight personal ownership with 'I' rather than generic 'We'"])
        roadmap.setdefault("technical_learning_roadmap", ["Phase 1: Fundamental Concepts", "Phase 2: Advanced System Trade-offs", "Phase 3: Real-world Case Studies"])
        roadmap.setdefault("recommended_resources", ["STAR Method Guide (uploaded KB)", "Technical Interview Reference PDF"])

        return roadmap
    except Exception as e:
        logger.error(f"Error in Learning Coach Agent: {e}")
        return {
            "weak_skills": ["Technical Depth", "STAR Framework"],
            "topics_to_revise": [f"{job_role} core technical concepts", "Behavioral answer structuring"],
            "recommended_practice_questions": [f"Explain a challenging problem in {job_role} and your resolution."],
            "daily_learning_plan": [
                {"day": i, "focus": f"Day {i}: Intensive Review", "action_items": ["Study targeted concepts", "Practice answering out loud"]}
                for i in range(1, 8)
            ],
            "weekly_preparation_plan": [
                {"week": 1, "goal": "Technical Foundations", "activities": ["Study documentation", "Practice basic questions"]},
                {"week": 2, "goal": "Behavioral Storytelling", "activities": ["Draft STAR stories", "Refine delivery"]},
                {"week": 3, "goal": "Advanced Scenarios", "activities": ["Practice architectural problems", "Mock drills"]},
                {"week": 4, "goal": "Final Polish", "activities": ["Timed mock interview", "Review notes"]}
            ],
            "confidence_improvement_tips": ["Pause before answering to structure thoughts.", "Speak clearly and maintain positive tone."],
            "behavioral_advice": ["Always elaborate using Situation, Task, Action, Result."],
            "technical_learning_roadmap": ["Step 1: Core Fundamentals", "Step 2: Practical Projects", "Step 3: Advanced Architecture"],
            "recommended_resources": ["Interview Preparation Guide PDF"]
        }
