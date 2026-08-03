import logging
from typing import Dict, Any, List, Optional
from models.groq_llm import invoke_groq
from rag.retriever import RAGRetriever

logger = logging.getLogger(__name__)

CHATBOT_SYSTEM_PROMPT = """You are an expert, professional AI Technical and HR Interviewer conducting an interactive mock interview.

Target Role: {job_role}
Experience Level: {experience_level}

Candidate Profile:
- Name: {candidate_name}
- Summary: {profile_summary}
- Skills: {skills}

Grounding Knowledge Base Context (RAG):
{rag_context}

Guidelines for your interaction:
1. Conduct a realistic, interactive interview.
2. After the candidate responds, give brief, constructive feedback (1-2 sentences) highlighting strengths or missing points.
3. Then ask the next relevant question (Technical, HR, Behavioral using STAR method, or Scenario-based).
4. Keep your overall response concise (3-5 sentences total) so the candidate stays engaged.
5. Maintain a professional, encouraging tone.
"""

def generate_chatbot_response(
    chat_history: List[Dict[str, str]],
    candidate_profile: Dict[str, Any],
    job_role: str,
    experience_level: str,
    vector_store_manager: Any,
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    RAG-Grounded Interactive Interview Chatbot Agent.
    - Searches RAG Vector Store for relevant context based on latest user response.
    - Synthesizes feedback and generates the next interviewer prompt.
    """
    candidate_name = candidate_profile.get("name", "Candidate")
    profile_summary = candidate_profile.get("profile_summary", "General Software Engineering candidate")
    skills = ", ".join(candidate_profile.get("skills", ["Software Engineering", "Problem Solving"]))

    # Extract last user message to query vector database
    last_user_message = ""
    for msg in reversed(chat_history):
        if msg.get("role") == "user":
            last_user_message = msg.get("content", "")
            break

    # RAG Vector Search for relevant context
    rag_context = ""
    retrieved_docs_sources = []
    if last_user_message and vector_store_manager:
        try:
            retriever = RAGRetriever(vector_store_manager)
            retrieved_docs = retriever.search_knowledge_base(last_user_message, top_k=2)
            if retrieved_docs:
                rag_context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
                retrieved_docs_sources = [doc.metadata.get("source", "Knowledge Base") for doc in retrieved_docs]
        except Exception as e:
            logger.warning(f"RAG search error in chatbot: {e}")

    # Build conversation context for LLM
    formatted_system = CHATBOT_SYSTEM_PROMPT.format(
        job_role=job_role,
        experience_level=experience_level,
        candidate_name=candidate_name,
        profile_summary=profile_summary,
        skills=skills,
        rag_context=rag_context if rag_context else "Standard interview preparation guidelines."
    )

    # Format transcript for prompt
    transcript_lines = []
    for msg in chat_history[-6:]:  # Keep last 6 messages for context length optimization
        role = "Interviewer (You)" if msg.get("role") == "assistant" else "Candidate"
        transcript_lines.append(f"{role}: {msg.get('content')}")

    prompt = "Full Conversation History:\n" + "\n".join(transcript_lines) + "\n\nInterviewer Next Response:"

    try:
        response_text = invoke_groq(
            prompt=prompt,
            system_prompt=formatted_system,
            api_key=api_key
        )
    except Exception as e:
        logger.error(f"Error calling LLM for chatbot: {e}")
        response_text = f"Thank you for your response! Let's move to the next question regarding your experience with {job_role}. Could you describe a challenging project you recently worked on?"

    return {
        "response": response_text,
        "rag_context": rag_context,
        "rag_sources": retrieved_docs_sources
    }
