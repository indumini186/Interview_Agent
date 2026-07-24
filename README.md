# 🤖 AI Interview Preparation Assistant

An intelligent, autonomous **Agentic AI** application built with **LangGraph**, **Groq Llama-3**, **FAISS / ChromaDB RAG**, and **Streamlit** to provide candidate resume analysis, tailored interview question generation, answer evaluation across 7 dimensions, and personalized learning roadmaps.

---

## 🌟 Real-World Problem Solved

Job seekers often struggle with interview preparation because:
- They lack visibility into role-specific interview questions.
- Professional interview coaching is expensive and inaccessible.
- They receive no objective feedback on their answers.
- They cannot systematically identify and bridge their technical/behavioral knowledge gaps.

The **AI Interview Preparation Assistant** solves this through a collaborating **4-Agent architecture** acting as an autonomous interview coach.

---

## 🏗️ Multi-Agent Architecture (LangGraph)

```
                       [ Resume PDF / Text ]
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Agent 1: Resume       │
                     │ Analyzer Agent        │
                     └───────────┬───────────┘
                                 │ Structured Profile JSON
                                 ▼
┌──────────────────┐ ┌───────────────────────┐
│ RAG Vector Store ├─► Agent 2: Question     │ (5 Technical, 3 HR,
│ (FAISS/Chroma)   │ │ Generator Agent       │  2 Behavioral, 2 Scenario)
└──────────────────┘ └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Candidate Answer      │
                     │ Submission            │
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Agent 3: Answer       │ (7 Multi-Metric Scores
                     │ Evaluator Agent       │  + STAR Method Check)
                     └───────────┬───────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │ Agent 4: Learning     │ (7-Day Daily Plan, 4-Week Strategy,
                     │ Coach Agent           │  RAG Recommended Resources)
                     └───────────────────────┘
```

### Agent Roles & Responsibilities

1. **Agent 1 - Resume Analyzer (`agents/resume_agent.py`)**:
   - Parses resume text via PyPDF.
   - Extracts candidate name, email, education, skills, projects, experience, certifications, and profile summary into structured JSON.

2. **Agent 2 - Question Generator (`agents/question_agent.py`)**:
   - Retrieves reference context from vector knowledge base using RAG.
   - Generates 12 tailored questions (5 Technical, 3 HR, 2 Behavioral, 2 Scenario) adapted to the candidate's profile, chosen role, experience level, and difficulty.

3. **Agent 3 - Answer Evaluator (`agents/evaluation_agent.py`)**:
   - Evaluates answers across 7 core metrics: Overall Score, Communication, Technical Accuracy, Confidence, Completeness, STAR Method Usage, and Grammar.
   - Generates model ideal answers and specific suggestions for improvement.

4. **Agent 4 - Learning Coach (`agents/learning_agent.py`)**:
   - Analyzes evaluation results and weak skills.
   - Generates a 7-day daily learning schedule, 4-week preparation strategy, behavioral/confidence tips, and RAG recommended study resources.

---

## 🔗 Agent Communication Diagram

Each LangGraph agent communicates by reading from and writing to a shared **`InterviewState`** TypedDict object. No agent directly calls another — they each transform the shared state via their node function.

```
┌─────────────────────────────────────────────────────────────────┐
│                     InterviewState (Shared)                     │
│  resume_text │ candidate_profile │ questions │ user_answers     │
│  evaluation_results │ learning_roadmap │ rag_context │ api_key  │
└─────────────────────────────────────────────────────────────────┘
        │               │               │               │
        ▼               ▼               ▼               ▼
  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ Agent 1  │───►│ Agent 2  │───►│ Agent 3  │───►│ Agent 4  │
  │ Resume   │    │ Question │    │ Answer   │    │ Learning │
  │ Analyzer │    │ Generator│    │ Evaluator│    │ Coach    │
  └──────────┘    └──────────┘    └──────────┘    └──────────┘
  Writes:         Reads:          Reads:          Reads:
  candidate_      candidate_      questions       evaluation_
  profile (JSON)  profile         user_answers    results
                  rag_context     Writes:         candidate_
                  Writes:         evaluation_     profile
                  questions       results (JSON)  Writes:
                  (JSON array)                    learning_
                                                  roadmap (JSON)
```

State transitions are orchestrated by **LangGraph `StateGraph`** in `agents/workflow.py`.

---

## 📚 RAG Pipeline Explanation

The **Retrieval-Augmented Generation (RAG)** pipeline enhances question generation and learning roadmap quality by grounding LLM responses in curated domain-specific knowledge.

```
 PDF Knowledge Guides
 (STAR Method, Technical,
  HR Behavioral)
        │
        ▼
 ┌─────────────┐
 │  PDF Loader │  ── rag/loader.py
 │  (PyPDF)    │     Extracts raw text per document
 └──────┬──────┘
        │
        ▼
 ┌─────────────────┐
 │  Text Splitter  │  ── rag/splitter.py
 │  (Recursive     │     Splits into 1000-char chunks
 │   Character)    │     with 150-char overlap
 └──────┬──────────┘
        │
        ▼
 ┌──────────────────────┐
 │  Embedding Model     │  ── rag/embeddings.py
 │  sentence-transformers│    all-MiniLM-L6-v2
 │  384-dim vectors     │    Maps text → dense vectors
 └──────┬───────────────┘
        │
        ▼
 ┌──────────────────────┐
 │  FAISS Vector Index  │  ── rag/vector_store.py
 │  (Local Disk Cache)  │     Persisted at assets/faiss_index/
 └──────┬───────────────┘
        │
        ▼
 ┌──────────────────────┐
 │  Similarity Search   │  ── rag/retriever.py
 │  top-k=3 chunks      │     Cosine similarity search
 │  per query           │     Returns most relevant chunks
 └──────┬───────────────┘
        │
        ▼
 ┌──────────────────────┐
 │  Context Injection   │     Formatted context string
 │  into LLM Prompt     │     injected into Agent 2 & 4
 └──────────────────────┘
```

### RAG Benefits in This App
- **Agent 2** receives domain knowledge about technical interview best practices when generating questions.
- **Agent 4** recommends study resources directly retrieved from the knowledge base, grounding recommendations in provided guides rather than hallucinating URLs.

---

## 🤖 Model-Choice Comparison Table

| Provider | Models Used | Speed | Cost | Free Tier | Best For |
|---|---|---|---|---|---|
| **Groq** ⚡ | `llama-3.3-70b-versatile`, `llama-3.1-8b-instant` | Ultra-Fast (500+ tok/s via LPU) | Free | ✅ Yes | Default choice; fastest multi-agent execution |
| **OpenRouter** 🌐 | `deepseek/deepseek-chat`, `anthropic/claude-3.5-sonnet`, `meta-llama/llama-3.3-70b-instruct`, `qwen/qwen-2.5-72b-instruct` | Medium–Fast | Pay-per-use ($0.0–$3/M tokens) | ✅ Free models available | Access to 200+ models via single API |
| **Google Gemini** 🔵 | `gemini-1.5-flash`, `gemini-1.5-pro` | Fast | Free flash; Pro paid | ✅ Flash tier free | Long-context reasoning, multimodal |
| **OpenAI** 🟢 | `gpt-4o-mini`, `gpt-4o` | Medium | $0.15–$5/M tokens | ❌ No free tier | Highest instruction-following quality |
| **Ollama (Local)** 🟠 | `llama3`, `mistral`, `phi3` | Depends on hardware | Free (local) | ✅ Fully offline | Privacy-sensitive use cases, no API key needed |

> **Recommendation**: Use **Groq** for development/testing (fastest, free). Use **OpenRouter with DeepSeek** for production quality at near-zero cost.

---

## 🚀 Key Features

- **Multi-Agent LangGraph Workflow**: State Graph linking 4 autonomous agents.
- **RAG Engine**: SentenceTransformers (`all-MiniLM-L6-v2`) embeddings with FAISS vector index (optional ChromaDB support).
- **Multi-LLM Provider Engine**: Support for **OpenRouter** (DeepSeek, Claude 3.5 Sonnet, Llama 3.3, GPT-4o), **Groq**, **Google Gemini**, **OpenAI**, and **Ollama (Local)**.
- **Interactive Streamlit Dashboard**: 5 rich tabs:
  - 📊 **Dashboard**: Candidate profile, extracted skills, and project summary.
  - 🎯 **Interview Session**: Filter questions by category, input responses, and autofill test answers.
  - 📈 **Feedback & Evaluation**: Metric cards, Plotly radar chart, per-question breakdown, and downloadable Markdown report.
  - 🎓 **Learning Coach**: 7-day daily schedule, 4-week timeline, behavioral tips, and recommended study guides.
  - 📚 **Knowledge Base**: Vector store manager, upload PDF guides, live vector search tester.

---

## 📂 Project Structure

```
Interview Agent/
├── app.py                     # Main Streamlit Dashboard Application
├── generate_samples.py        # Generator for sample PDFs (resume & KB guides)
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── agents/
│   ├── __init__.py
│   ├── resume_agent.py        # Agent 1: Resume Analyzer
│   ├── question_agent.py      # Agent 2: Question Generator
│   ├── evaluation_agent.py    # Agent 3: Answer Evaluator
│   ├── learning_agent.py      # Agent 4: Learning Coach
│   └── workflow.py            # LangGraph StateGraph Orchestration
├── rag/
│   ├── __init__.py
│   ├── embeddings.py          # SentenceTransformers (all-MiniLM-L6-v2)
│   ├── loader.py              # PDF document loader
│   ├── splitter.py            # Recursive character text splitter
│   ├── vector_store.py        # FAISS & ChromaDB vector store manager
│   └── retriever.py           # RAG search retriever
├── models/
│   ├── __init__.py
│   └── groq_llm.py            # Multi-LLM provider factory (Groq, OpenRouter, Gemini, OpenAI, Ollama)
├── utils/
│   ├── __init__.py
│   ├── config.py              # System configuration & constants
│   ├── pdf_reader.py          # PyPDF reader helper
│   └── parser.py              # JSON parsing helper
└── assets/
    ├── sample_resume.pdf      # Auto-generated sample resume
    └── knowledge_base/        # PDF knowledge guides (STAR, Technical, HR)
```

---

## 🛠️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/indumini186/Interview_Agent.git
cd Interview_Agent
```

### 2. Create Virtual Environment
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

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
# Optional for other providers:
# OPENROUTER_API_KEY=sk-or-v1-your_key_here
# GEMINI_API_KEY=AIzaSy_your_key_here
# OPENAI_API_KEY=sk-your_key_here
```
*(Alternatively, enter your API key directly into the Streamlit sidebar at runtime.)*

### 5. Generate Sample Assets & Run
```bash
python generate_samples.py
streamlit run app.py
```

---

## 🌐 Live Demo

> 🔗 **[AI Interview Preparation Assistant — Live Demo](https://interviewagent-g93odkwv5wvnvohdfupdyz.streamlit.app/)**

*(Deployed on Streamlit Community Cloud)*

---

## ☁️ Deployment Guide (Streamlit Cloud)

1. Push the repository to **GitHub**.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in.
3. Click **"New App"** and select your repository and branch (`main`).
4. Set Main file path to `app.py`.
5. Under **Advanced Settings > Secrets**, add your API key:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```
6. Click **Deploy!**

---

## ⚠️ Known Limitations

| Limitation | Details |
|---|---|
| **No real-time audio input** | Answers must be typed; no voice/speech-to-text support currently. |
| **Single session state** | Interview results reset on page refresh; no database persistence. |
| **RAG requires initial KB upload** | Knowledge base must be seeded with PDFs before RAG retrieval is active. |
| **LLM output variability** | Generated questions and evaluations may vary across identical runs due to LLM temperature. |
| **No user authentication** | The app has no login/account system; all users share the same session. |
| **FAISS index not thread-safe** | Concurrent multi-user access to FAISS may produce race conditions in cloud environments. |
| **OpenRouter rate limits** | Free-tier OpenRouter models have per-minute rate limits that may cause delays under heavy use. |
| **Evaluation subjectivity** | The 7-metric scoring is LLM-generated and may not fully replicate real human interviewer standards. |

---

## 📜 License

MIT License. Built for agentic AI interview coaching.
