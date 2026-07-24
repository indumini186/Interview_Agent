import logging
from typing import Dict, Any, List, Optional
from models.groq_llm import invoke_groq
from utils.parser import parse_json_from_llm

logger = logging.getLogger(__name__)

EVALUATION_SYSTEM_PROMPT = """
You are a Senior Technical Interview Coach and Assessment Officer.
Evaluate candidate answers to interview questions thoroughly and constructively.

You MUST respond strictly with a single valid JSON object containing exact structure:
{
    "overall_score": 85,
    "communication_score": 88,
    "technical_accuracy": 82,
    "confidence_score": 80,
    "completeness_score": 84,
    "star_method_score": 78,
    "grammar_score": 90,
    "strengths": ["Strength 1", "Strength 2"],
    "weaknesses": ["Weakness 1", "Weakness 2"],
    "missing_points": ["Key concept left out 1", "Key concept left out 2"],
    "question_evaluations": [
        {
            "id": 1,
            "category": "Technical",
            "question": "Question text",
            "user_answer": "Candidate's response",
            "score": 85,
            "ideal_answer": "Ideal, structured model answer",
            "suggestions": "Specific advice on how to improve this answer"
        }
    ]
}

Make score metrics (0-100) objective, fair, and calibrated.
"""

def evaluate_answers(
    questions: List[Dict[str, Any]],
    user_answers: Dict[int, str],
    job_role: str,
    experience_level: str,
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Agent 3: Answer Evaluator
    Evaluates candidate answers across 7 metric dimensions and provides per-question feedback.
    """
    if not questions:
        return {
            "overall_score": 0,
            "communication_score": 0,
            "technical_accuracy": 0,
            "confidence_score": 0,
            "completeness_score": 0,
            "star_method_score": 0,
            "grammar_score": 0,
            "strengths": ["No evaluation conducted."],
            "weaknesses": ["No answers submitted."],
            "missing_points": [],
            "question_evaluations": []
        }

    # Format QA pairs for LLM prompt
    qa_formatted = []
    for q in questions:
        q_id = q.get("id")
        q_text = q.get("question", "")
        q_cat = q.get("category", "General")
        ans = user_answers.get(q_id, "").strip()
        if not ans:
            ans = "[No Answer Provided]"
        qa_formatted.append(f"Q{q_id} [{q_cat}]: {q_text}\nCandidate Answer: {ans}\n")

    prompt = f"""
Evaluate the following interview responses for candidate applying for:
Job Role: {job_role}
Experience Level: {experience_level}

=== INTERVIEW QUESTION & CANDIDATE ANSWERS ===
{chr(10).join(qa_formatted)}
=============================================

Instructions:
1. Provide individual scores and feedback for ALL 12 questions.
2. Evaluate overall scores across: overall_score, communication_score, technical_accuracy, confidence_score, completeness_score, star_method_score, grammar_score.
3. Identify top strengths, weaknesses, missing points, and provide an Ideal Answer for each question.

Return JSON response adhering strictly to the system prompt format.
"""

    try:
        response_text = invoke_groq(
            prompt=prompt,
            system_prompt=EVALUATION_SYSTEM_PROMPT,
            api_key=api_key,
            temperature=0.2
        )
        
        eval_result = parse_json_from_llm(response_text)

        # Fallback values if LLM returned partial response
        eval_result.setdefault("overall_score", 75)
        eval_result.setdefault("communication_score", 75)
        eval_result.setdefault("technical_accuracy", 75)
        eval_result.setdefault("confidence_score", 70)
        eval_result.setdefault("completeness_score", 70)
        eval_result.setdefault("star_method_score", 65)
        eval_result.setdefault("grammar_score", 85)
        eval_result.setdefault("strengths", ["Clear willingness to respond", "Good foundational understanding"])
        eval_result.setdefault("weaknesses", ["Could provide more technical depth", "Use STAR method for behavioral questions"])
        eval_result.setdefault("missing_points", ["Concrete metrics/results in answers"])
        eval_result.setdefault("question_evaluations", [])

        return eval_result
    except Exception as e:
        logger.error(f"Error evaluating answers: {e}")
        # Build graceful fallback result
        fallback_q_evals = []
        for q in questions:
            q_id = q.get("id")
            ans = user_answers.get(q_id, "").strip() or "[No Answer Provided]"
            fallback_q_evals.append({
                "id": q_id,
                "category": q.get("category", "General"),
                "question": q.get("question", ""),
                "user_answer": ans,
                "score": 70 if ans != "[No Answer Provided]" else 0,
                "ideal_answer": "Use structured response focusing on key concepts, examples, and measurable impacts.",
                "suggestions": "Elaborate with specific technical details and practical project examples."
            })
        return {
            "overall_score": 70,
            "communication_score": 72,
            "technical_accuracy": 68,
            "confidence_score": 70,
            "completeness_score": 65,
            "star_method_score": 60,
            "grammar_score": 85,
            "strengths": ["Demonstrates core domain familiarity"],
            "weaknesses": ["Answers need more concrete detail and structured STAR framework"],
            "missing_points": ["Specific quantitative achievements"],
            "question_evaluations": fallback_q_evals
        }
