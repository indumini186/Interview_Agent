# 🤖 AI Interview Preparation Assistant (Agentic AI)

An intelligent, autonomous **Agentic AI** application built with **LangGraph**, **Groq / OpenRouter**, **FAISS / ChromaDB RAG**, and **Streamlit** that acts as an end-to-end interview coach. It performs candidate resume analysis, tailored interview question generation, real-time RAG interactive chat interviewing, 7-metric answer evaluation, and personalized learning roadmaps.

> 🔗 **Live Public Demo**: [https://interviewagent-g93odkwv5wvnvohdfupdyz.streamlit.app/](https://interviewagent-g93odkwv5wvnvohdfupdyz.streamlit.app/)

---

## 📌 1. Project Description & Problem Addressed

Job seekers across technical and non-technical sectors face major challenges during interview preparation:
- **Lack of role-specific alignment**: Standard question banks are generic and fail to adapt to a candidate's actual resume or target experience level.
- **High cost of professional coaching**: One-on-one human interview coaching is expensive and inaccessible to many applicants.
- **Absence of objective feedback**: Practice without feedback leads to repeating structural and technical mistakes.
- **Unidentified knowledge gaps**: Candidates struggle to organize a targeted study plan to address their weak areas efficiently.

The **AI Interview Preparation Assistant** solves these problems using a collaborative 4-Agent architecture grounded in domain-specific interview knowledge bases (STAR method, system design principles, HR guidelines).

---

## 🧩 2. Agentic Design Patterns (Requirement 4a)

This application implements **4 distinct Agentic AI design patterns**:

| Design Pattern | Implementation in Code | Description & Role |
|---|---|---|
| **1. Orchestrator-Worker** | [`agents/workflow.py`](file:///e:/Interview%20Agent/Interview%20Agent/agents/workflow.py) | LangGraph `StateGraph` orchestrates state flow across 4 specialized worker agents (`resume_analyzer` ➔ `question_generator` ➔ `answer_evaluator` ➔ `learning_coach`). |
| **2. Planning & Task Decomposition** | [`agents/resume_agent.py`](file:///e:/Interview%20Agent/Interview%20Agent/agents/resume_agent.py)<br>[`agents/learning_agent.py`](file:///e:/Interview%20Agent/Interview%20Agent/agents/learning_agent.py) | Decomposes unstructured candidate resumes into structured JSON profiles and breaks down candidate weak points into a 7-Day daily schedule and 4-Week preparation strategy. |
| **3. Tool-Use / RAG Retrieval** | [`rag/retriever.py`](file:///e:/Interview%20Agent/Interview%20Agent/rag/retriever.py)<br>[`agents/chatbot_agent.py`](file:///e:/Interview%20Agent/Interview%20Agent/agents/chatbot_agent.py) | Agents dynamically query the vector database tool (`FAISS` / `ChromaDB`) to fetch relevant interview domain context for question generation, live chat, and study guide recommendations. |
| **4. Reflection & Self-Critique** | [`agents/evaluation_agent.py`](file:///e:/Interview%20Agent/Interview%20Agent/agents/evaluation_agent.py) | Evaluates candidate responses against 7 distinct scoring dimensions (Technical accuracy, STAR method usage, completeness, grammar, etc.), generating ideal model answers and self-critiquing missing points. |

---

## 🔗 3. Agent-to-Agent Communication (Requirement 4b)

The application utilizes **LangGraph State Orchestration** for agent-to-agent communication. All agents exchange structured messages by reading from and updating a shared **`InterviewState`** schema (TypedDict).

### Message Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           InterviewState (Shared State)                         │
│  resume_text │ candidate_profile │ questions │ user_answers │ evaluation_results  │
│  learning_roadmap │ rag_context │ chat_messages │ api_key                       │
└─────────────────────────────────────────────────────────────────────────────────┘
         │                          │                          │
         ▼                          ▼                          ▼
  ┌──────────────┐           ┌──────────────┐           ┌──────────────┐
  │   Agent 1    │──────────►│   Agent 2    │──────────►│   Agent 3    │
  │   Resume     │           │   Question   │           │   Answer     │
  │  Analyzer    │           │  Generator   │           │  Evaluator   │
  └──────────────┘           └──────────────┘           └──────────────┘
  Writes:                    Reads:                     Reads:
  candidate_profile          candidate_profile          questions, user_answers
  (Structured JSON)          rag_context                Writes:
                             Writes:                    evaluation_results
                             questions (JSON)           (7-Metric Scores JSON)
                                                               │
                                                               ▼
                                                        ┌──────────────┐
                                                        │   Agent 4    │
                                                        │   Learning   │
                                                        │    Coach     │
                                                        └──────────────┘
                                                        Reads:
                                                        evaluation_results
                                                        candidate_profile
                                                        Writes:
                                                        learning_roadmap
```

---

## 🎯 4. Model Selection Strategy (Requirement 4c)

To optimize for **latency, cost, context window, and reasoning quality**, different models across Groq and OpenRouter are deliberately assigned to sub-tasks rather than using a single model.

### Sub-Task Model Comparison & Justification Table

| Sub-task | Model (Provider) | Latency | Cost / 1M Tokens | Context Window | Reasoning Quality | Why Chosen |
|---|---|---|---|---|---|---|
| **Intent Routing & Resume Parsing** | `llama-3.1-8b-instant` (Groq) | ~50 ms (Ultra Fast) | Free | 128k | Good | Low latency and zero cost. High speed for fast JSON extraction from resume text. |
| **Question Generation & Live Chat** | `llama-3.3-70b-versatile` (Groq) | ~250 ms (Fast) | Free | 128k | Very High | Excellent balance of high instruction following, quick conversational turnarounds, and zero cost. |
| **Deep Evaluation & Synthesis** | `deepseek/deepseek-chat` (OpenRouter) | ~800 ms (Medium) | $0.14 / $0.28 | 64k | Superior | Deep reasoning ability for 7-metric evaluation and ideal answer generation at near-zero cost. |
| **RAG Vector Embedding** | `all-MiniLM-L6-v2` (SentenceTransformers) | Local (<10 ms) | $0.00 (Free Local) | 512 tok | High Vector Density | Fast, zero-latency local embedding generation for 384-dimensional vector indexing. |

---

## 📚 5. RAG Integration & Retrieval Evaluation (Requirement 4d)

### RAG Pipeline Architecture
- **Corpus Ingestion**: Domain-specific PDFs (STAR method guidelines, Technical System Design guides, HR behavioral interview frameworks) located in `assets/knowledge_base/`.
- **Chunking Strategy**: [`rag/splitter.py`](file:///e:/Interview%20Agent/Interview%20Agent/rag/splitter.py) uses `RecursiveCharacterTextSplitter` with **chunk size = 1000 characters** and **chunk overlap = 150 characters**.
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` generating 384-dimensional dense vectors.
- **Vector Store**: `FAISS` (Facebook AI Similarity Search) persisted locally under `assets/faiss_index/` (with optional `ChromaDB` support).

```
 Raw Knowledge PDFs ──► PDF Loader ──► Text Splitter (1000/150) ──► MiniLM Embeddings ──► FAISS Vector Store ──► Similarity Search (top-k=3) ──► Agent Context Injection
```

### Retrieval Evaluation (5 Sample Queries)

| # | Sample Query | Top Retrieved Context Source | Retrieved Content Excerpt | Relevant? | Evaluation Comment |
|---|---|---|---|---|---|
| 1 | *"How to structure behavioral answers using STAR?"* | `star_method_guide.pdf` | *"Situation: Set context. Task: Describe responsibility. Action: Detail steps taken. Result: Share outcomes with metrics."* | ✅ **Yes** | Highly relevant; directly provided the 4-part STAR framework needed for behavioral question evaluation. |
| 2 | *"System design microservices vs monolith trade-offs"* | `system_design_guide.pdf` | *"Microservices enable independent scaling and fault isolation, but introduce network latency and distributed state complexity."* | ✅ **Yes** | Accurately retrieved core architectural trade-offs injected into Agent 2 technical questions. |
| 3 | *"HR conflict resolution questions"* | `hr_interview_guide.pdf` | *"When answering conflict questions, focus on professional resolution, active listening, and team alignment over personal victory."* | ✅ **Yes** | Grounded Agent 3's feedback on candidate conflict-resolution answers. |
| 4 | *"Python performance optimization and memory management"* | `technical_questions_db.pdf` | *"Use generators for large data streams, leverage slots to reduce object memory footprint, and profile with cProfile."* | ✅ **Yes** | Relevant technical context retrieved for Python backend role questions. |
| 5 | *"How to handle unexpected production downtime in scenario question"* | `scenario_incident_management.pdf` | *"Prioritize incident communication, rollback bad deployments, isolate root cause via logs, and hold blameless post-mortems."* | ✅ **Yes** | Precise incident management procedure retrieved for scenario evaluation. |

---

## 🛠️ 6. Installation & Local Setup

### 1. Clone Repository
```bash
git clone https://github.com/indumini186/Interview_Agent.git
cd Interview_Agent
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Streamlit Secrets / Environment
Create `.streamlit/secrets.toml` or `.env` in the root directory:
```toml
GROQ_API_KEY = "gsk_your_groq_api_key_here"
# Optional secondary providers:
OPENROUTER_API_KEY = "sk-or-v1-your_openrouter_key_here"
```

### 5. Run Application
```bash
python generate_samples.py
streamlit run app.py
```

---

## ☁️ 7. Streamlit Deployment & Secrets Management (Requirement 4e & 4f)

- **Live URL**: [https://interviewagent-g93odkwv5wvnvohdfupdyz.streamlit.app/](https://interviewagent-g93odkwv5wvnvohdfupdyz.streamlit.app/)
- **Secrets Management**: API keys are injected securely via **Streamlit Cloud Secrets** (`.streamlit/secrets.toml`). No API keys or secrets are committed to the git repository.
- **Git Hygiene**: `.gitignore` strictly excludes `.streamlit/secrets.toml`, virtual environments (`venv/`), and raw vector caches.

---

## ⚠️ 8. Known Limitations

| Limitation | Technical Explanation & Impact |
|---|---|
| **No Real-Time Audio (Speech-to-Text)** | Candidates must type responses; real-time voice input is not currently implemented. |
| **Session Memory Scope** | Conversation history is stored in Streamlit `session_state` and resets upon full browser refresh. |
| **FAISS Concurrency Limit** | Local FAISS index is single-threaded; high concurrent multi-user writes may cause race conditions on free-tier hosting. |
| **Free-tier Model Rate Limits** | Public Groq / OpenRouter free-tier endpoints may occasionally throw 429 rate limit errors during heavy burst traffic. |

---

## 📜 License
MIT License. Developed for Agentic AI application assessment.
