import os
import logging
from typing import Optional, Any
from langchain_core.messages import SystemMessage, HumanMessage
from utils.config import GROQ_API_KEY, DEFAULT_GROQ_MODEL, FALLBACK_GROQ_MODEL, DEFAULT_TEMPERATURE

logger = logging.getLogger(__name__)

# Available LLM Providers
SUPPORTED_PROVIDERS = ["Groq", "OpenRouter", "Google Gemini", "OpenAI", "Ollama (Local)"]

OPENROUTER_MODELS = [
    "deepseek/deepseek-chat",
    "meta-llama/llama-3.3-70b-instruct",
    "anthropic/claude-3.5-sonnet",
    "openai/gpt-4o-mini",
    "qwen/qwen-2.5-72b-instruct"
]

def _get_key(key_name: str) -> str:
    """Retrieve API key from OS environment or Streamlit secrets without exposing it."""
    val = os.getenv(key_name, "")
    if val:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key_name in st.secrets:
            return st.secrets[key_name]
    except Exception:
        pass
    return ""

def get_llm(
    provider: str = "Groq",
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE
) -> Any:
    """
    Initialize and return a LangChain LLM instance based on selected provider.
    
    Supported Providers:
    - Groq
    - OpenRouter (Access 200+ models like DeepSeek, Claude, Llama, GPT)
    - Google Gemini
    - OpenAI
    - Ollama (Local)
    """
    provider_name = (provider or "Groq").strip()
    
    if provider_name == "OpenRouter":
        from langchain_openai import ChatOpenAI
        effective_key = api_key or _get_key("OPENROUTER_API_KEY") or _get_key("GROQ_API_KEY")
        if not effective_key:
            raise ValueError("OpenRouter API Key missing! Please enter your OpenRouter API Key in sidebar.")
        effective_model = model_name or os.getenv("OPENROUTER_MODEL_NAME") or "deepseek/deepseek-chat"
        return ChatOpenAI(
            openai_api_key=effective_key,
            openai_api_base="https://openrouter.ai/api/v1",
            model_name=effective_model,
            temperature=temperature,
            default_headers={
                "HTTP-Referer": "https://github.com/indumini186/Interview_Agent",
                "X-Title": "AI Interview Preparation Assistant"
            }
        )

    elif provider_name == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        effective_key = api_key or _get_key("GEMINI_API_KEY") or _get_key("GOOGLE_API_KEY")
        if not effective_key:
            raise ValueError("Google Gemini API Key missing! Please enter your Gemini API Key in sidebar.")
        effective_model = model_name or os.getenv("GEMINI_MODEL_NAME") or "gemini-1.5-flash"
        return ChatGoogleGenerativeAI(
            google_api_key=effective_key,
            model=effective_model,
            temperature=temperature
        )

    elif provider_name == "OpenAI":
        from langchain_openai import ChatOpenAI
        effective_key = api_key or _get_key("OPENAI_API_KEY")
        if not effective_key:
            raise ValueError("OpenAI API Key missing! Please enter your OpenAI API Key in sidebar.")
        effective_model = model_name or os.getenv("OPENAI_MODEL_NAME") or "gpt-4o-mini"
        return ChatOpenAI(
            openai_api_key=effective_key,
            model_name=effective_model,
            temperature=temperature
        )

    elif provider_name == "Ollama (Local)":
        from langchain_community.chat_models import ChatOllama
        effective_model = model_name or "llama3"
        return ChatOllama(
            model=effective_model,
            temperature=temperature
        )

    else:
        # Default Provider: Groq
        from langchain_groq import ChatGroq
        effective_key = api_key or _get_key("GROQ_API_KEY") or GROQ_API_KEY
        if not effective_key:
            raise ValueError("Groq API key missing! Please set GROQ_API_KEY in environment or sidebar.")
        effective_model = model_name or os.getenv("GROQ_MODEL_NAME") or DEFAULT_GROQ_MODEL

        try:
            return ChatGroq(
                groq_api_key=effective_key,
                model_name=effective_model,
                temperature=temperature
            )
        except Exception as e:
            logger.warning(f"Failed to initialize ChatGroq with {effective_model}: {e}. Falling back to {FALLBACK_GROQ_MODEL}")
            return ChatGroq(
                groq_api_key=effective_key,
                model_name=FALLBACK_GROQ_MODEL,
                temperature=temperature
            )

def invoke_groq(
    prompt: str,
    system_prompt: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    provider: Optional[str] = None,
    model_name: Optional[str] = None
) -> str:
    """
    Invoke LLM with system and user messages across supported providers.
    """
    selected_provider = provider or os.getenv("LLM_PROVIDER", "Groq")
    llm = get_llm(provider=selected_provider, api_key=api_key, model_name=model_name, temperature=temperature)
    
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    response = llm.invoke(messages)
    return response.content
