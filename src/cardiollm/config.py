"""Central configuration for CardioLLM.

Every setting can be overridden with an environment variable or a `.env` file
at the project root (see `.env.example`). Relative paths are resolved from the
project root, so the app behaves the same whatever folder you start it from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:  # python-dotenv is optional; without it we just read the real environment.
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def _path(env_name: str, default: str) -> Path:
    p = Path(os.getenv(env_name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


def _float(env_name: str, default: float) -> float:
    return float(os.getenv(env_name, default))


def _int(env_name: str, default: int) -> int:
    return int(os.getenv(env_name, default))


def _bool(env_name: str, default: bool) -> bool:
    value = os.getenv(env_name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Trained artifacts (produced by the Colab notebooks, copied into models/)
    ecg_model_path: Path = field(default_factory=lambda: _path("ECG_MODEL_PATH", "models/ecg/ecg_resnet1d.pt"))
    risk_model_path: Path = field(default_factory=lambda: _path("RISK_MODEL_PATH", "models/risk/risk_model.joblib"))

    # Retrieval augmented generation. Defaults = the configuration chosen in notebook 04;
    # after running it, paste the .env lines it prints if it picked something else.
    kb_dir: Path = field(default_factory=lambda: _path("KB_DIR", "data/knowledge_base"))
    rag_index_dir: Path = field(default_factory=lambda: _path("RAG_INDEX_DIR", "models/rag_index"))
    rag_top_k: int = field(default_factory=lambda: _int("RAG_TOP_K", 4))
    # Passages kept from one document. 1 gives a shorter prompt, which matters for a local model on CPU.
    rag_max_chunks_per_doc: int = field(default_factory=lambda: _int("RAG_MAX_CHUNKS_PER_DOC", 2))
    retriever_mode: str = field(default_factory=lambda: os.getenv("RETRIEVER_MODE", "dense"))  # dense | bm25 | hybrid
    hybrid_method: str = field(default_factory=lambda: os.getenv("HYBRID_METHOD", "rrf"))  # rrf | weighted
    hybrid_alpha: float = field(default_factory=lambda: _float("HYBRID_ALPHA", 0.5))  # weight of dense in "weighted"
    rrf_k: int = field(default_factory=lambda: _int("RRF_K", 60))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    embedding_query_prefix: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
    )
    embedding_doc_prefix: str = field(default_factory=lambda: os.getenv("EMBEDDING_DOC_PREFIX", ""))
    embedding_max_seq_length: int = field(default_factory=lambda: _int("EMBEDDING_MAX_SEQ_LENGTH", 256))
    bm25_k1: float = field(default_factory=lambda: _float("BM25_K1", 0.9))
    bm25_b: float = field(default_factory=lambda: _float("BM25_B", 0.9))
    text_remove_stopwords: bool = field(default_factory=lambda: _bool("TEXT_REMOVE_STOPWORDS", True))
    text_lemmatize: bool = field(default_factory=lambda: _bool("TEXT_LEMMATIZE", False))
    text_stem: bool = field(default_factory=lambda: _bool("TEXT_STEM", False))
    text_expand_abbrev: bool = field(default_factory=lambda: _bool("TEXT_EXPAND_ABBREV", True))

    def text_options(self) -> dict:
        """Preprocessing options for the sparse retriever (rag/text_preprocessing.py)."""
        return {
            "remove_stop": self.text_remove_stopwords,
            "lemmatize": self.text_lemmatize,
            "stem": self.text_stem,
            "expand_abbrev": self.text_expand_abbrev,
        }

    # LLM served through any OpenAI compatible endpoint (Ollama by default)
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "cardiollm"))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "ollama"))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.2))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 700))
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 180))
    # Only for reasoning models such as Groq's openai/gpt-oss-*: low | medium | high. Empty = not sent.
    llm_reasoning_effort: str = field(default_factory=lambda: os.getenv("LLM_REASONING_EFFORT", ""))
    history_messages: int = field(default_factory=lambda: _int("HISTORY_MESSAGES", 10))

    # Optional hosted model (Groq) that the user can switch on from the interface, per message.
    # Without GROQ_API_KEY the switch is shown but disabled. The key never leaves the server.
    groq_base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    # gpt-oss counts its short reasoning in these tokens, so it needs more room than the local model.
    groq_max_tokens: int = field(default_factory=lambda: _int("GROQ_MAX_TOKENS", 2000))
    groq_reasoning_effort: str = field(default_factory=lambda: os.getenv("GROQ_REASONING_EFFORT", "low"))
    groq_timeout_s: float = field(default_factory=lambda: _float("GROQ_TIMEOUT_S", 120))

    # Conversation history (LangGraph checkpoints + list of conversations), on this machine only
    chat_db_path: Path = field(default_factory=lambda: _path("CHAT_DB_PATH", "data/conversations.sqlite"))

    # Safety
    emergency_number: str = field(default_factory=lambda: os.getenv("EMERGENCY_NUMBER", "your local emergency number"))
    # Remove medication amounts from answers (true) or only add a warning note (false).
    safety_redact_doses: bool = field(default_factory=lambda: _bool("SAFETY_REDACT_DOSES", True))

    # API server
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _int("API_PORT", 8000))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","))
    )


settings = Settings()
