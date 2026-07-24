import logging
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

from agents.resume_agent import analyze_resume
from agents.question_agent import generate_interview_questions
from agents.evaluation_agent import evaluate_answers
from agents.learning_agent import generate_learning_roadmap

logger = logging.getLogger(__name__)

# State definition for LangGraph workflow
class InterviewState(TypedDict, total=False):
    resume_text: str
    job_role: str
    experience_level: str
    difficulty: str
    api_key: Optional[str]
    candidate_profile: Dict[str, Any]
    questions: List[Dict[str, Any]]
    user_answers: Dict[int, str]
    evaluation_results: Dict[str, Any]
    learning_roadmap: Dict[str, Any]
    rag_context: str

# Node functions
def resume_analyzer_node(state: InterviewState) -> Dict[str, Any]:
    """Node 1: Resume Analyzer Agent"""
    logger.info("Executing Node 1: Resume Analyzer Agent...")
    profile = analyze_resume(
        resume_text=state.get("resume_text", ""),
        api_key=state.get("api_key")
    )
    return {"candidate_profile": profile}

def question_generator_node(state: InterviewState) -> Dict[str, Any]:
    """Node 2: Question Generator Agent"""
    logger.info("Executing Node 2: Question Generator Agent...")
    questions = generate_interview_questions(
        candidate_profile=state.get("candidate_profile", {}),
        job_role=state.get("job_role", "Software Engineer"),
        experience_level=state.get("experience_level", "Mid-Level"),
        difficulty=state.get("difficulty", "Medium"),
        rag_context=state.get("rag_context", ""),
        api_key=state.get("api_key")
    )
    return {"questions": questions}

def answer_evaluator_node(state: InterviewState) -> Dict[str, Any]:
    """Node 3: Answer Evaluator Agent"""
    logger.info("Executing Node 3: Answer Evaluator Agent...")
    eval_results = evaluate_answers(
        questions=state.get("questions", []),
        user_answers=state.get("user_answers", {}),
        job_role=state.get("job_role", "Software Engineer"),
        experience_level=state.get("experience_level", "Mid-Level"),
        api_key=state.get("api_key")
    )
    return {"evaluation_results": eval_results}

def learning_coach_node(state: InterviewState) -> Dict[str, Any]:
    """Node 4: Learning Coach Agent"""
    logger.info("Executing Node 4: Learning Coach Agent...")
    roadmap = generate_learning_roadmap(
        evaluation_results=state.get("evaluation_results", {}),
        candidate_profile=state.get("candidate_profile", {}),
        job_role=state.get("job_role", "Software Engineer"),
        rag_resources_context=state.get("rag_context", ""),
        api_key=state.get("api_key")
    )
    return {"learning_roadmap": roadmap}

# Build LangGraph Workflow
def build_interview_agent_graph():
    """
    Constructs and compiles the 4-agent LangGraph workflow.
    """
    workflow = StateGraph(InterviewState)

    # Add Nodes
    workflow.add_node("resume_analyzer", resume_analyzer_node)
    workflow.add_node("question_generator", question_generator_node)
    workflow.add_node("answer_evaluator", answer_evaluator_node)
    workflow.add_node("learning_coach", learning_coach_node)

    # Add Edges
    workflow.set_entry_point("resume_analyzer")
    workflow.add_edge("resume_analyzer", "question_generator")
    workflow.add_edge("question_generator", "answer_evaluator")
    workflow.add_edge("answer_evaluator", "learning_coach")
    workflow.add_edge("learning_coach", END)

    app = workflow.compile()
    return app
