import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Groq API Constants
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
FALLBACK_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_TEMPERATURE = 0.3

# Embedding & Vector Store Constants
EMBEDDINGS_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# System Directories & Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
KNOWLEDGE_BASE_DIR = os.path.join(ASSETS_DIR, "knowledge_base")
FAISS_INDEX_PATH = os.path.join(ASSETS_DIR, "faiss_index")
CHROMA_DB_PATH = os.path.join(ASSETS_DIR, "chroma_db")

# Ensure required directories exist
os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(KNOWLEDGE_BASE_DIR, exist_ok=True)

# Selectable Options for Dashboard
JOB_ROLES = [
    "Software Engineer",
    "Full Stack Developer",
    "Backend Developer",
    "Frontend Developer",
    "Data Scientist",
    "AI / ML Engineer",
    "DevOps Engineer",
    "Cloud Architect",
    "Product Manager",
    "Cybersecurity Analyst",
    "Data Engineer"
]

EXPERIENCE_LEVELS = [
    "Internship (0 yrs)",
    "Entry Level (0-2 yrs)",
    "Mid Level (3-5 yrs)",
    "Senior Level (5+ yrs)",
    "Lead / Principal (8+ yrs)"
]

DIFFICULTY_LEVELS = [
    "Easy",
    "Medium",
    "Hard",
    "Expert"
]

QUESTION_DISTRIBUTION = {
    "Technical": 5,
    "HR": 3,
    "Behavioral": 2,
    "Scenario": 2
}
