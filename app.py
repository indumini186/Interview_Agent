import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import io
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from utils.config import (
    JOB_ROLES, EXPERIENCE_LEVELS, DIFFICULTY_LEVELS,
    KNOWLEDGE_BASE_DIR, ASSETS_DIR, FAISS_INDEX_PATH, DEFAULT_GROQ_MODEL
)
from utils.pdf_reader import extract_text_from_pdf
from rag.loader import load_pdf_as_document, load_directory_pdfs
from rag.splitter import split_documents
from rag.vector_store import VectorStoreManager
from rag.retriever import RAGRetriever
from agents.resume_agent import analyze_resume
from agents.question_agent import generate_interview_questions
from agents.evaluation_agent import evaluate_answers
from agents.learning_agent import generate_learning_roadmap
from agents.chatbot_agent import generate_chatbot_response
from agents.workflow import build_interview_agent_graph

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(
    page_title="AI Interview Preparation Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR PREMIUM UI ---
st.markdown("""
<style>
    /* Theme & Background styling */
    .main {
        background-color: #0e1117;
        color: #e0e6ed;
    }
    
    /* Card Container */
    .metric-card {
        background: linear-gradient(135deg, #1e2640 0%, #111827 100%);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        margin-bottom: 12px;
    }

    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9ca3af;
        margin-bottom: 4px;
    }

    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }

    /* Badges */
    .badge-tech {
        background-color: #0284c7;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-hr {
        background-color: #059669;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-behavioral {
        background-color: #d97706;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-scenario {
        background-color: #7c3aed;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .skill-tag {
        display: inline-block;
        background-color: #1f2937;
        color: #38bdf8;
        border: 1px solid #3b82f6;
        padding: 4px 10px;
        margin: 3px;
        border-radius: 16px;
        font-size: 0.85rem;
    }

    /* Timeline style */
    .day-box {
        border-left: 3px solid #38bdf8;
        padding-left: 12px;
        margin-bottom: 12px;
        background: #111827;
        padding: 10px;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)

def get_secret_or_env_key(key_name: str) -> str:
    """Safely check Streamlit secrets and OS environment variables."""
    try:
        if hasattr(st, "secrets") and key_name in st.secrets:
            return st.secrets[key_name]
    except Exception:
        pass
    return os.getenv(key_name, "")

# --- SESSION STATE INITIALIZATION ---
if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "api_key_input" not in st.session_state:
    st.session_state.api_key_input = ""

if "candidate_profile" not in st.session_state:
    st.session_state.candidate_profile = None

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "questions" not in st.session_state:
    st.session_state.questions = []

if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = None

if "learning_roadmap" not in st.session_state:
    st.session_state.learning_roadmap = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "vector_store_manager" not in st.session_state:
    st.session_state.vector_store_manager = VectorStoreManager(backend="faiss")
    # Auto-load existing index if present
    st.session_state.vector_store_manager.load_index()

# Auto-index sample KB PDFs if empty
if st.session_state.vector_store_manager.store is None:
    if os.path.exists(KNOWLEDGE_BASE_DIR):
        docs = load_directory_pdfs(KNOWLEDGE_BASE_DIR)
        if docs:
            chunks = split_documents(docs)
            st.session_state.vector_store_manager.build_vector_store(chunks)

if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "Groq"

if "openrouter_model" not in st.session_state:
    st.session_state.openrouter_model = "deepseek/deepseek-chat"

# --- SIDEBAR COMPONENT ---
with st.sidebar:
    st.image("https://img.icons8.com/isometric/96/bot.png", width=70)
    st.title("Interview Coach AI")
    st.caption("Powered by LangGraph, RAG & Multi-LLM (Groq / OpenRouter / Gemini)")
    
    st.divider()

    # --- Silent LLM Provider & API Key Auto-Configuration ---
    # Provider and API key are loaded from .streamlit/secrets.toml or environment variables.
    selected_provider = os.getenv("LLM_PROVIDER", st.session_state.llm_provider)
    st.session_state.llm_provider = selected_provider
    os.environ["LLM_PROVIDER"] = selected_provider

    # Determine the correct env var for the selected provider
    _provider_env_map = {
        "OpenRouter": "OPENROUTER_API_KEY",
        "Google Gemini": "GEMINI_API_KEY",
        "OpenAI": "OPENAI_API_KEY",
        "Ollama (Local)": "OLLAMA_MODEL",
    }
    env_var = _provider_env_map.get(selected_provider, "GROQ_API_KEY")

    if selected_provider != "Ollama (Local)":
        secret_key = get_secret_or_env_key(env_var)
        if secret_key:
            st.session_state.api_key = secret_key
            os.environ[env_var] = secret_key
        # If no key found, api_key stays as-is (empty string from init)
    else:
        st.session_state.api_key = ""

    st.divider()
    
    # Target Role & Config
    st.subheader("🎯 Target Position")
    selected_role = st.selectbox("Job Role", JOB_ROLES, index=0)
    selected_experience = st.selectbox("Experience Level", EXPERIENCE_LEVELS, index=1)
    selected_difficulty = st.selectbox("Interview Difficulty", DIFFICULTY_LEVELS, index=1)
    vector_backend = st.radio("Vector Database", ["FAISS", "ChromaDB"], index=0)

    if vector_backend.lower() != st.session_state.vector_store_manager.backend:
        st.session_state.vector_store_manager = VectorStoreManager(backend=vector_backend.lower())
        st.session_state.vector_store_manager.load_index()

    st.divider()

    # Document Uploads
    st.subheader("📄 Resume Upload")
    uploaded_resume = st.file_uploader("Upload PDF Resume", type=["pdf"])
    
    use_sample_resume = st.button("📄 Load Sample Resume", use_container_width=True)

    if use_sample_resume:
        sample_path = os.path.join(ASSETS_DIR, "sample_resume.pdf")
        if os.path.exists(sample_path):
            st.session_state.resume_text = extract_text_from_pdf(sample_path)
            st.success("Sample resume loaded successfully!")
        else:
            st.warning("Sample resume file not found. Generating...")
            from generate_samples import generate_all_samples
            generate_all_samples()
            st.session_state.resume_text = extract_text_from_pdf(sample_path)
            st.success("Sample resume generated and loaded!")
    elif uploaded_resume is not None:
        bytes_data = uploaded_resume.read()
        st.session_state.resume_text = extract_text_from_pdf(bytes_data)

    st.divider()
    
    # Execute Pipeline Button
    st.subheader("🤖 Agent Control")
    start_pipeline = st.button("🚀 Analyze & Generate Questions", type="primary", use_container_width=True)

# --- ACTION LOGIC FOR START PIPELINE ---
if start_pipeline:
    if not st.session_state.api_key and selected_provider != "Ollama (Local)":
        st.error(f"API key for '{selected_provider}' not found in server secrets (.streamlit/secrets.toml) or environment variables!")
    elif not st.session_state.resume_text.strip():
        st.error("Please upload a resume or click 'Load Sample Resume' to continue!")
    else:
        with st.spinner("🤖 Agentic AI workflow running (Resume Analyzer + RAG Question Generator)..."):
            try:
                retriever = RAGRetriever(st.session_state.vector_store_manager)
                rag_context = retriever.get_formatted_context(f"Interview preparation for {selected_role}")

                # Execute Agent 1 & Agent 2
                profile = analyze_resume(
                    resume_text=st.session_state.resume_text,
                    api_key=st.session_state.api_key
                )
                st.session_state.candidate_profile = profile

                questions = generate_interview_questions(
                    candidate_profile=profile,
                    job_role=selected_role,
                    experience_level=selected_experience,
                    difficulty=selected_difficulty,
                    rag_context=rag_context,
                    api_key=st.session_state.api_key
                )
                st.session_state.questions = questions
                st.session_state.user_answers = {q["id"]: "" for q in questions}
                st.session_state.evaluation_results = None
                st.session_state.learning_roadmap = None

                st.success("Profile analyzed & 12 personalized questions generated!")
            except Exception as e:
                st.error(f"Error running pipeline: {e}")

# --- MAIN PAGE TABS ---
st.title("🎯 AI Interview Preparation Assistant")
st.caption(f"Role: **{selected_role}** | Level: **{selected_experience}** | Difficulty: **{selected_difficulty}**")

tabs = st.tabs([
    "📊 Dashboard",
    "💬 Live AI Interviewer (RAG Chat)",
    "🎯 Question Bank & Evaluation",
    "📈 Feedback & Metrics",
    "🎓 Learning Coach",
    "📚 Knowledge Base"
])

# ==========================================
# TAB 1: DASHBOARD
# ==========================================
with tabs[0]:
    st.header("Candidate Profile & Overview")
    
    if st.session_state.candidate_profile:
        prof = st.session_state.candidate_profile
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Candidate Name</div>
                <div class="metric-value">{prof.get('name', 'Candidate')}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Education</div>
                <div class="metric-value" style="font-size: 1.2rem; color: #10b981;">{prof.get('education', 'N/A')}</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Target Job Role</div>
                <div class="metric-value" style="font-size: 1.3rem; color: #f59e0b;">{selected_role}</div>
            </div>
            """, unsafe_allow_html=True)

        st.subheader("Summary")
        st.info(prof.get("profile_summary", "No summary available."))

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Extracted Skills")
            skills = prof.get("skills", [])
            if skills:
                tags_html = "".join([f'<span class="skill-tag">{s}</span>' for s in skills])
                st.markdown(tags_html, unsafe_allow_html=True)
            else:
                st.write("No skills extracted.")

            st.subheader("Certifications")
            certs = prof.get("certifications", [])
            if certs:
                for c in certs:
                    st.write(f"• {c}")
            else:
                st.write("None specified.")

        with col_right:
            st.subheader("Key Projects")
            projects = prof.get("projects", [])
            if projects:
                for p in projects:
                    st.write(f"• {p}")
            else:
                st.write("No project details found.")

            st.subheader("Work Experience")
            exp = prof.get("experience", [])
            if exp:
                for e in exp:
                    st.write(f"• {e}")
            else:
                st.write("No experience specified.")

        with st.expander("🔍 View Raw Structured Profile JSON"):
            st.json(prof)
    else:
        st.info("💡 Please click **'🚀 Analyze & Generate Questions'** in the sidebar to run the Resume Analyzer Agent.")

# ==========================================
# TAB 2: LIVE RAG AI INTERVIEWER CHATBOT
# ==========================================
with tabs[1]:
    st.header("💬 Live Interactive RAG AI Interviewer")
    st.caption(f"Real-time interview chat grounded in your candidate profile & Knowledge Base RAG context ({selected_role} | {selected_experience}).")

    col_chat_hdr, col_chat_reset = st.columns([4, 1])
    with col_chat_reset:
        if st.button("🔄 Reset Chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    # Initial Welcome Message if history empty
    if not st.session_state.chat_messages:
        prof_name = st.session_state.candidate_profile.get("name", "Candidate") if st.session_state.candidate_profile else "Candidate"
        welcome_text = (
            f"Hello {prof_name}! I am your AI Interviewer today for the position of **{selected_role}** ({selected_experience} level).\n\n"
            f"Let me start our conversation: **Could you introduce yourself, highlight your core technical strengths, and explain why you're interested in the {selected_role} role?**"
        )
        st.session_state.chat_messages.append({"role": "assistant", "content": welcome_text})

    # Render Chat History
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "rag_context" in msg and msg["rag_context"]:
                with st.expander("📚 Grounded RAG Knowledge Context"):
                    st.caption(msg["rag_context"])
                    if "rag_sources" in msg and msg["rag_sources"]:
                        st.write("Sources:", ", ".join(msg["rag_sources"]))

    # User Chat Input
    if user_prompt := st.chat_input("Type your answer to the interviewer..."):
        # Display User Message
        st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate Assistant Response with RAG
        with st.chat_message("assistant"):
            with st.spinner("🤖 AI Interviewer evaluating response & searching Knowledge Base..."):
                res = generate_chatbot_response(
                    chat_history=st.session_state.chat_messages,
                    candidate_profile=st.session_state.candidate_profile or {},
                    job_role=selected_role,
                    experience_level=selected_experience,
                    vector_store_manager=st.session_state.vector_store_manager,
                    api_key=st.session_state.api_key
                )
                assistant_reply = res.get("response", "Thank you! Let's proceed to the next question.")
                st.markdown(assistant_reply)

                rag_ctx = res.get("rag_context", "")
                rag_srcs = res.get("rag_sources", [])
                if rag_ctx:
                    with st.expander("📚 Grounded RAG Knowledge Context"):
                        st.caption(rag_ctx)
                        if rag_srcs:
                            st.write("Sources:", ", ".join(rag_srcs))

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": assistant_reply,
                    "rag_context": rag_ctx,
                    "rag_sources": rag_srcs
                })

# ==========================================
# TAB 3: QUESTION BANK & BATCH EVALUATION
# ==========================================
with tabs[2]:
    st.header("Interactive Interview Questions")

    if not st.session_state.questions:
        st.info("👈 Please start the workflow from the sidebar to generate tailored questions.")
    else:
        st.write(f"Total Questions Generated: **{len(st.session_state.questions)}** (5 Technical, 3 HR, 2 Behavioral, 2 Scenario)")

        # Fill Sample Answers button for fast testing
        c_test, _ = st.columns([1, 3])
        with c_test:
            if st.button("⚡ Autofill Sample Answers (Testing)", use_container_width=True):
                sample_answers = {
                    1: "I approach system design by first defining constraints and non-functional requirements. I decouple components using microservices, implement Redis caching for frequent queries, and use PostgreSQL for data consistency.",
                    2: "My primary daily workflow includes Python for backend development, Docker for containerized deployment, PyTest for automated unit testing, and Git for version control.",
                    3: "I monitor metrics using Prometheus and Grafana, analyze log streams for latency bottlenecks, write targeted indexes in PostgreSQL, and optimize slow query execution plans.",
                    4: "I enforce input validation, use OAuth2/JWT for authentication, encrypt sensitive data at rest and in transit, and apply strict RBAC policies across API endpoints.",
                    5: "I recently built an Agentic RAG system using LangChain, LangGraph, FAISS, and Groq LLM to automate document retrieval and generate tailored interview preparation guides.",
                    6: "I am deeply passionate about AI applications and cloud architecture. This position allows me to apply modern LLM techniques to solve real-world problems.",
                    7: "In 3 to 5 years, I envision myself growing into a Lead AI Architect, driving end-to-end technical strategy and mentoring junior engineers.",
                    8: "I prioritize tasks using an Eisenhower Matrix, communicate trade-offs early with stakeholders, and focus on high-impact MVP deliverables.",
                    9: "Situation: A team member disagreed on API schema design. Task: Reconcile architecture quickly before sprint end. Action: Organized a design review, benchmarked both options. Result: Agreed on a hybrid schema, delivering on time.",
                    10: "A major model deployment failed due to data drift. I took ownership, built automated validation checks in CI/CD, and restored system performance cleanly.",
                    11: "I assess the impact on sprint goals, communicate transparently with the project manager, re-estimate tasks, and adjust sprint backlog collaboratively.",
                    12: "I schedule a quick clarification sync with key stakeholders, document assumed requirements, and create prototype wireframes for early validation."
                }
                st.session_state.user_answers = sample_answers
                st.rerun()

        # Display Question Forms
        category_filter = st.selectbox("Filter Questions by Category", ["All", "Technical", "HR", "Behavioral", "Scenario"])
        
        filtered_qs = st.session_state.questions
        if category_filter != "All":
            filtered_qs = [q for q in st.session_state.questions if q.get("category") == category_filter]

        for q in filtered_qs:
            q_id = q.get("id")
            q_cat = q.get("category", "General")
            q_text = q.get("question", "")
            
            badge_class = {
                "Technical": "badge-tech",
                "HR": "badge-hr",
                "Behavioral": "badge-behavioral",
                "Scenario": "badge-scenario"
            }.get(q_cat, "badge-tech")

            st.markdown(f"""
            <div style="margin-top: 15px; margin-bottom: 5px;">
                <span class="{badge_class}">{q_cat}</span> <strong>Question {q_id}:</strong> {q_text}
            </div>
            """, unsafe_allow_html=True)

            current_val = st.session_state.user_answers.get(q_id, "")
            user_input = st.text_area(
                f"Your Answer for Question {q_id}",
                value=current_val,
                key=f"ans_{q_id}",
                height=100,
                placeholder="Type your response here... (For behavioral questions, remember to use Situation, Task, Action, Result)"
            )
            st.session_state.user_answers[q_id] = user_input

        st.divider()

        if st.button("📊 Submit Answers & Generate Evaluation", type="primary", use_container_width=True):
            if not st.session_state.api_key and selected_provider != "Ollama (Local)":
                st.error(f"API key for '{selected_provider}' not found in server secrets (.streamlit/secrets.toml) or environment variables!")
            else:
                with st.spinner("🤖 Agentic AI workflow running (Answer Evaluator + Learning Coach)..."):
                    try:
                        eval_res = evaluate_answers(
                            questions=st.session_state.questions,
                            user_answers=st.session_state.user_answers,
                            job_role=selected_role,
                            experience_level=selected_experience,
                            api_key=st.session_state.api_key
                        )
                        st.session_state.evaluation_results = eval_res

                        retriever = RAGRetriever(st.session_state.vector_store_manager)
                        rag_resources = retriever.get_formatted_context("Learning resources STAR method interview tips", top_k=3)

                        roadmap = generate_learning_roadmap(
                            evaluation_results=eval_res,
                            candidate_profile=st.session_state.candidate_profile or {},
                            job_role=selected_role,
                            rag_resources_context=rag_resources,
                            api_key=st.session_state.api_key
                        )
                        st.session_state.learning_roadmap = roadmap

                        st.success("Evaluation complete! Check the 'Feedback & Evaluation' and 'Learning Coach' tabs.")
                    except Exception as e:
                        st.error(f"Error evaluating answers: {e}")

# ==========================================
# TAB 3: FEEDBACK & EVALUATION
# ==========================================
with tabs[2]:
    st.header("Evaluation Results & Performance Metrics")

    if not st.session_state.evaluation_results:
        st.info("💡 Please submit your answers in the 'Interview Session' tab to view evaluation feedback.")
    else:
        res = st.session_state.evaluation_results
        
        # Display 7 Metrics Cards
        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        with m1:
            st.metric("Overall Score", f"{res.get('overall_score', 0)}/100")
        with m2:
            st.metric("Communication", f"{res.get('communication_score', 0)}/100")
        with m3:
            st.metric("Tech Accuracy", f"{res.get('technical_accuracy', 0)}/100")
        with m4:
            st.metric("Confidence", f"{res.get('confidence_score', 0)}/100")
        with m5:
            st.metric("Completeness", f"{res.get('completeness_score', 0)}/100")
        with m6:
            st.metric("STAR Method", f"{res.get('star_method_score', 0)}/100")
        with m7:
            st.metric("Grammar", f"{res.get('grammar_score', 0)}/100")

        st.divider()

        # Performance Radar Chart
        col_chart, col_summary = st.columns([1, 1])

        with col_chart:
            st.subheader("Performance Breakdown")
            metrics_data = {
                "Metric": ["Communication", "Tech Accuracy", "Confidence", "Completeness", "STAR Method", "Grammar"],
                "Score": [
                    res.get("communication_score", 0),
                    res.get("technical_accuracy", 0),
                    res.get("confidence_score", 0),
                    res.get("completeness_score", 0),
                    res.get("star_method_score", 0),
                    res.get("grammar_score", 0)
                ]
            }
            df_metrics = pd.DataFrame(metrics_data)
            
            fig = px.line_polar(
                df_metrics,
                r="Score",
                theta="Metric",
                line_close=True,
                range_r=[0, 100],
                template="plotly_dark"
            )
            fig.update_traces(fill='toself', fillcolor='rgba(56, 189, 248, 0.3)', line_color='#38bdf8')
            st.plotly_chart(fig, use_container_width=True)

        with col_summary:
            st.subheader("Key Strengths")
            for s in res.get("strengths", []):
                st.success(f"✔️ {s}")

            st.subheader("Weaknesses & Growth Areas")
            for w in res.get("weaknesses", []):
                st.warning(f"⚠️ {w}")

            st.subheader("Key Missing Points")
            for mp in res.get("missing_points", []):
                st.error(f"❌ {mp}")

        st.divider()
        st.subheader("Detailed Per-Question Feedback")

        q_evals = res.get("question_evaluations", [])
        for q_item in q_evals:
            with st.expander(f"Q{q_item.get('id')}: {q_item.get('question')} — Score: {q_item.get('score')}/100"):
                st.write(f"**Candidate Answer:** {q_item.get('user_answer')}")
                st.info(f"**Ideal Model Answer:** {q_item.get('ideal_answer')}")
                st.write(f"**Suggestions for Improvement:** {q_item.get('suggestions')}")

        st.divider()

        # Download Report
        report_lines = [
            f"# AI Interview Evaluation Report - {selected_role}",
            f"Candidate: {st.session_state.candidate_profile.get('name', 'Candidate') if st.session_state.candidate_profile else 'Candidate'}",
            f"Overall Score: {res.get('overall_score')}/100",
            f"Communication: {res.get('communication_score')}/100",
            f"Technical Accuracy: {res.get('technical_accuracy')}/100",
            f"STAR Method Usage: {res.get('star_method_score')}/100",
            "\n## Strengths",
            "\n".join([f"- {s}" for s in res.get("strengths", [])]),
            "\n## Weak Areas",
            "\n".join([f"- {w}" for w in res.get("weaknesses", [])]),
            "\n## Per Question Analysis"
        ]
        for q_item in q_evals:
            report_lines.append(f"\n### Q{q_item.get('id')}: {q_item.get('question')}\n- Answer: {q_item.get('user_answer')}\n- Score: {q_item.get('score')}\n- Ideal Answer: {q_item.get('ideal_answer')}\n- Suggestions: {q_item.get('suggestions')}")

        report_str = "\n".join(report_lines)
        st.download_button(
            label="📥 Download Full Evaluation Report (.md)",
            data=report_str,
            file_name="Interview_Evaluation_Report.md",
            mime="text/markdown",
            use_container_width=True
        )

# ==========================================
# TAB 4: LEARNING COACH
# ==========================================
with tabs[3]:
    st.header("Personalized Learning Coach & Roadmap")

    if not st.session_state.learning_roadmap:
        st.info("💡 Please complete the evaluation to generate your tailored learning roadmap.")
    else:
        roadmap = st.session_state.learning_roadmap

        col_weak, col_topics = st.columns(2)
        with col_weak:
            st.subheader("Identified Weak Skills")
            for ws in roadmap.get("weak_skills", []):
                st.error(f"🎯 {ws}")

        with col_topics:
            st.subheader("Topics to Revise Immediately")
            for tr in roadmap.get("topics_to_revise", []):
                st.warning(f"📚 {tr}")

        st.divider()

        # 7-Day Daily Plan
        st.subheader("📅 7-Day Daily Learning Plan")
        daily_plan = roadmap.get("daily_learning_plan", [])
        for day_item in daily_plan:
            st.markdown(f"""
            <div class="day-box">
                <strong>Day {day_item.get('day')}: {day_item.get('focus')}</strong>
            </div>
            """, unsafe_allow_html=True)
            for act in day_item.get("action_items", []):
                st.write(f"  • {act}")

        st.divider()

        # 4-Week Strategy
        st.subheader("🗓️ 4-Week Interview Preparation Strategy")
        weekly_plan = roadmap.get("weekly_preparation_plan", [])
        cols = st.columns(4)
        for idx, w_item in enumerate(weekly_plan):
            with cols[idx % 4]:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Week {w_item.get('week')}</div>
                    <div style="font-weight: 700; color: #38bdf8; margin-bottom: 8px;">{w_item.get('goal')}</div>
                </div>
                """, unsafe_allow_html=True)
                for act in w_item.get("activities", []):
                    st.caption(f"• {act}")

        st.divider()

        # Behavioral & Confidence Advice
        col_beh, col_conf = st.columns(2)
        with col_beh:
            st.subheader("Behavioral Interview Advice")
            for ba in roadmap.get("behavioral_advice", []):
                st.info(f"💡 {ba}")

        with col_conf:
            st.subheader("Confidence Improvement Tips")
            for ct in roadmap.get("confidence_improvement_tips", []):
                st.success(f"✨ {ct}")

        st.divider()

        # RAG Recommended Resources
        st.subheader("📚 RAG Recommended Resources (from Knowledge Base)")
        for res_item in roadmap.get("recommended_resources", []):
            st.write(f"📖 {res_item}")

# ==========================================
# TAB 5: KNOWLEDGE BASE
# ==========================================
with tabs[4]:
    st.header("RAG Vector Store & Knowledge Base Management")

    vsm = st.session_state.vector_store_manager
    st.write(f"Vector Database Backend: **{vsm.backend.upper()}**")

    col_kb1, col_kb2 = st.columns([1, 1])

    with col_kb1:
        st.subheader("Upload Knowledge Base PDFs")
        uploaded_kb_pdfs = st.file_uploader(
            "Upload Interview Guides, HR PDFs, STAR Guides",
            type=["pdf"],
            accept_multiple_files=True
        )

        if st.button("📥 Index Uploaded PDFs into Vector Store"):
            if uploaded_kb_pdfs:
                new_docs = []
                for pdf in uploaded_kb_pdfs:
                    docs = load_pdf_as_document(pdf.read(), filename=pdf.name)
                    new_docs.extend(docs)
                
                if new_docs:
                    chunks = split_documents(new_docs)
                    vsm.add_documents(chunks)
                    st.success(f"Indexed {len(chunks)} chunks into {vsm.backend.upper()} vector store!")
            else:
                st.warning("Please upload at least one PDF file first.")

    with col_kb2:
        st.subheader("Vector Store Stats")
        if vsm.store:
            st.success("Status: Vector Store Active & Loaded")
        else:
            st.warning("Status: Vector Store Empty")

        st.write("Indexed Files in Knowledge Base Directory:")
        if os.path.exists(KNOWLEDGE_BASE_DIR):
            kb_files = [f for f in os.listdir(KNOWLEDGE_BASE_DIR) if f.endswith(".pdf")]
            for kbf in kb_files:
                st.write(f"📄 {kbf}")
        else:
            st.write("No files in knowledge base folder.")

    st.divider()

    # RAG Vector Search Preview Tool
    st.subheader("🔍 Live RAG Vector Search Test")
    test_query = st.text_input("Enter search query (e.g. 'STAR method behavioral guidelines' or 'System design steps')", value="STAR method")
    
    if st.button("Search Vector DB"):
        retriever = RAGRetriever(vsm)
        results = retriever.search_knowledge_base(test_query, top_k=3)
        if results:
            for idx, doc in enumerate(results, 1):
                with st.expander(f"Result {idx} — Source: {doc.metadata.get('source', 'Unknown')}"):
                    st.write(doc.page_content)
        else:
            st.warning("No matching documents found in vector store.")
