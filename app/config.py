from dataclasses import dataclass, replace
import os
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

load_dotenv()


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _env_or_default(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _service_url(base_url: str, path: str) -> str:
    """Derive a DashScope service endpoint from the configured chat host."""
    parsed = urlsplit(base_url)
    if not parsed.scheme or not parsed.netloc:
        return path
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


_DEFAULT_CHAT_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
)
_CHAT_URL = os.getenv("DASHSCOPE_BASE_URL", _DEFAULT_CHAT_URL)
_DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS = 180

_DEFAULT_TEXT_FAST_MODELS = (
    "qwen3-8b,qwen3-14b,qwen-flash,qwen-flash-2025-07-28,qwen3.6-flash,"
    "qwen3.5-flash,qwen3.6-flash-2026-04-16,qwen3.7-flash,qwen3.8-flash"
)
_DEFAULT_TEXT_BALANCED_MODELS = (
    "qwen3.5-27b,qwen3.6-27b,qwen3.8-27b,qwen3.6-plus,qwen3.7-plus,"
    "qwen3.5-plus-2026-04-20,qwen-plus-1220,qwen3.5-plus-2026-02-15,"
    "qwen-plus-latest,qwen-plus-2025-09-11,qwen3.7-plus-2026-05-26,"
    "qwen-plus-2025-01-25,qwen-plus-2025-04-28,qwen3.5-plus,"
    "qwen-plus-2025-07-14,qwen3.6-plus-2026-04-02"
)
_DEFAULT_TEXT_REASONING_MODELS = (
    "qwen-max,qwen3-max,qwen3-max-2026-01-23,qwen3.7-max,"
    "qwen3.7-max-2026-06-08,qwen3.7-max-preview,qwen3.7-max-2026-05-17,"
    "qwen3.8-max"
)
_DEFAULT_TEXT_THINKING_MODELS = (
    "qwen3-30b-a3b-thinking-2507,qwen3-235b-a22b-thinking-2507"
)
_DEFAULT_TEXT_THINKING_FALLBACK_MODELS = (
    "qwen3.7-plus,qwen3.7-max,qwen3.8-max"
)


@dataclass(frozen=True)
class Settings:
    app_name: str = "选择之前 API"
    api_prefix: str = "/api/v1"
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    dashscope_base_url: str = _CHAT_URL
    # "bailian" is the original behavior. "openai" is a local reproduction
    # option; get_settings() then points the chat fields below at OpenAI.
    llm_provider: str = _env_or_default("LLM_PROVIDER", "bailian").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base_url: str = _env_or_default(
        "OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"
    )
    openai_model: str = _env_or_default("OPENAI_MODEL", "gpt-6.2-sol")
    openai_fast_model: str = _env_or_default("OPENAI_FAST_MODEL", "gpt-6-luna")
    openai_reasoning_effort: str = _env_or_default("OPENAI_REASONING_EFFORT", "low")
    qwen_model: str = os.getenv("QWEN_MODEL", "qwen3.6-plus")
    qwen_fast_model: str = os.getenv("QWEN_FAST_MODEL", "qwen3.6-flash")
    qwen_fast_models: tuple[str, ...] = _csv(
        _env_or_default("QWEN_FAST_MODELS", _DEFAULT_TEXT_FAST_MODELS)
    )
    qwen_balanced_models: tuple[str, ...] = _csv(
        _env_or_default("QWEN_BALANCED_MODELS", _DEFAULT_TEXT_BALANCED_MODELS)
    )
    qwen_reasoning_models: tuple[str, ...] = _csv(
        _env_or_default("QWEN_REASONING_MODELS", _DEFAULT_TEXT_REASONING_MODELS)
    )
    # ``reasoning`` is retained as the compatibility name for the former
    # comprehensive (non-thinking) tier. New clients use ``comprehensive``.
    qwen_comprehensive_models: tuple[str, ...] = _csv(
        _env_or_default(
            "QWEN_COMPREHENSIVE_MODELS",
            os.getenv("QWEN_REASONING_MODELS", _DEFAULT_TEXT_REASONING_MODELS),
        )
    )
    qwen_thinking_models: tuple[str, ...] = _csv(
        _env_or_default("QWEN_THINKING_MODELS", _DEFAULT_TEXT_THINKING_MODELS)
    )
    qwen_thinking_fallback_models: tuple[str, ...] = _csv(
        _env_or_default(
            "QWEN_THINKING_FALLBACK_MODELS",
            _DEFAULT_TEXT_THINKING_FALLBACK_MODELS,
        )
    )
    thinking_budget: int = int(os.getenv("THINKING_BUDGET", "4096"))
    thinking_request_timeout_seconds: float = float(
        os.getenv("THINKING_REQUEST_TIMEOUT", "240")
    )
    thinking_preserve_history: bool = os.getenv(
        "THINKING_PRESERVE_HISTORY", "false"
    ).lower() in {"1", "true", "yes", "on"}
    trial_base_model: str = os.getenv("TRIAL_BASE_MODEL", "")
    trial_sft_model: str = os.getenv("TRIAL_SFT_MODEL", "")
    trial_verifier_model: str = os.getenv("TRIAL_VERIFIER_MODEL", "")
    trial_teacher_model: str = os.getenv("TRIAL_TEACHER_MODEL", "qwen3-vl-plus")
    trial_review_model: str = os.getenv(
        "TRIAL_REVIEW_MODEL", "qwen3-vl-235b-a22b-instruct"
    )
    trial_teacher_prompt_version: str = os.getenv(
        "TRIAL_TEACHER_PROMPT_VERSION", "trial-teacher-v1"
    )
    trial_teacher_cache_path: str = os.getenv(
        "TRIAL_TEACHER_CACHE_PATH", "datasets/trial_agent/v1/teacher_cache.sqlite3"
    )
    trial_verifier_min_evidence_coverage: float = float(
        os.getenv("TRIAL_VERIFIER_MIN_EVIDENCE_COVERAGE", "0.75")
    )
    bailian_vision_model: str = os.getenv("BAILIAN_VISION_MODEL", "qwen-vl-ocr")
    ocr_fast_models: tuple[str, ...] = _csv(
        _env_or_default("OCR_FAST_MODELS", "qwen3-vl-flash-2026-01-22")
    )
    ocr_specialist_models: tuple[str, ...] = _csv(
        _env_or_default("OCR_SPECIALIST_MODELS", "qwen3.5-ocr,qwen-vl-ocr-2025-11-20")
    )
    vision_general_models: tuple[str, ...] = _csv(
        _env_or_default(
            "VISION_GENERAL_MODELS",
            "qwen3-vl-plus,qwen3-vl-32b-instruct,qwen3-vl-235b-a22b-instruct",
        )
    )
    vision_reasoning_models: tuple[str, ...] = _csv(
        _env_or_default("VISION_REASONING_MODELS", "qwen3-vl-235b-a22b-thinking")
    )
    multimodal_max_pages: int = int(os.getenv("MULTIMODAL_MAX_PAGES", "8"))
    # qwen3.6-plus can legitimately take around 90s for structured profile
    # proposals; keep enough headroom for the upstream response before
    # returning a 504 to the client.
    request_timeout_seconds: float = float(
        os.getenv("LLM_REQUEST_TIMEOUT", str(_DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS))
    )
    # Global process-wide guard for all text, vision and retrieval model calls.
    # The queue is FIFO, so requests above these limits wait instead of being
    # rejected or asking the user to retry.
    llm_max_concurrency: int = int(os.getenv("LLM_MAX_CONCURRENCY", "12"))
    llm_model_max_concurrency: int = int(
        os.getenv("LLM_MODEL_MAX_CONCURRENCY", "1")
    )
    llm_model_failure_threshold: int = int(
        os.getenv("LLM_MODEL_FAILURE_THRESHOLD", "2")
    )
    llm_model_cooldown_seconds: float = float(
        os.getenv("LLM_MODEL_COOLDOWN_SECONDS", "60")
    )
    llm_max_requests_per_minute: int = int(
        os.getenv("LLM_MAX_REQUESTS_PER_MINUTE", "180")
    )
    profile_db_path: str = os.getenv("PROFILE_DB_PATH", "profile.db")
    auth_session_ttl_hours: int = int(os.getenv("AUTH_SESSION_TTL_HOURS", str(24 * 30)))
    knowledge_dir: str = os.getenv("KNOWLEDGE_DIR", "knowledge/public")
    knowledge_db_path: str = os.getenv("KNOWLEDGE_DB_PATH", "knowledge.db")
    bailian_embedding_url: str = _env_or_default(
        "BAILIAN_EMBEDDING_URL",
        _service_url(
            _CHAT_URL,
            "/api/v1/services/embeddings/text-embedding/text-embedding",
        ),
    )
    bailian_embedding_model: str = os.getenv(
        "BAILIAN_EMBEDDING_MODEL", "qwen3.7-text-embedding"
    )
    bailian_embedding_dimension: int = int(
        os.getenv("BAILIAN_EMBEDDING_DIMENSION", "1024")
    )
    bailian_embedding_batch_size: int = int(
        os.getenv("BAILIAN_EMBEDDING_BATCH_SIZE", "20")
    )
    bailian_rerank_url: str = _env_or_default(
        "BAILIAN_RERANK_URL",
        _service_url(_CHAT_URL, "/api/v1/services/rerank/text-rerank/text-rerank"),
    )
    bailian_rerank_model: str = os.getenv(
        "BAILIAN_RERANK_MODEL", "qwen3-rerank"
    )
    bailian_rerank_fallback_model: str = os.getenv(
        "BAILIAN_RERANK_FALLBACK_MODEL", "gte-rerank-v2"
    )
    # Vector is the current best-performing default on the expanded set.
    # Adaptive is an opt-in cost-aware rerank experiment; hybrid reproduces
    # the fixed fusion + rerank ablation arm.
    rag_retriever_mode: str = os.getenv("RAG_RETRIEVER_MODE", "vector")
    rag_candidate_limit: int = int(os.getenv("RAG_CANDIDATE_LIMIT", "20"))
    rag_rerank_limit: int = int(os.getenv("RAG_RERANK_LIMIT", "5"))
    # Tuned on scripts/rag_eval_cases_v3.json: a shorter RRF tail and a
    # relevance-heavy MMR pass improve MRR without changing Hit@1/Hit@5.
    rag_rrf_k: float = float(os.getenv("RAG_RRF_K", "20"))
    rag_rrf_anchor_lexical_weight: float = float(
        os.getenv("RAG_RRF_ANCHOR_LEXICAL_WEIGHT", "0")
    )
    rag_mmr_relevance_weight: float = float(
        os.getenv("RAG_MMR_RELEVANCE_WEIGHT", "0.65")
    )
    rag_adaptive_margin: float = float(os.getenv("RAG_ADAPTIVE_MARGIN", "0.055"))
    rag_adaptive_rerank_min_margin: float = float(
        os.getenv("RAG_ADAPTIVE_RERANK_MIN_MARGIN", "0.02")
    )
    cors_origins: tuple[str, ...] = _csv(
        os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    )

    @property
    def qwen_configured(self) -> bool:
        return bool(self.dashscope_api_key)


def _with_openai(settings: Settings) -> Settings:
    """Route chat and vision to OpenAI; keep retrieval local.

    Bailian retrieval URLs are blanked so the OpenAI key can never be sent to
    Aliyun, and career retrieval uses the local FTS5 index.
    """
    main = (settings.openai_model,)
    fast = (settings.openai_fast_model,)
    return replace(
        settings,
        dashscope_api_key=settings.openai_api_key,
        dashscope_base_url=settings.openai_base_url,
        qwen_model=settings.openai_model,
        qwen_fast_model=settings.openai_fast_model,
        qwen_fast_models=fast,
        qwen_balanced_models=main,
        qwen_reasoning_models=main,
        qwen_comprehensive_models=main,
        qwen_thinking_models=main,
        qwen_thinking_fallback_models=(),
        trial_base_model=settings.openai_model,
        trial_sft_model="",
        trial_verifier_model="",
        bailian_vision_model=settings.openai_model,
        ocr_fast_models=main,
        ocr_specialist_models=main,
        vision_general_models=main,
        vision_reasoning_models=main,
        rag_retriever_mode="fts",
        bailian_embedding_url="",
        bailian_rerank_url="",
    )


def get_settings() -> Settings:
    settings = Settings()
    if settings.llm_provider == "openai":
        return _with_openai(settings)
    if settings.llm_provider != "bailian":
        raise ValueError("LLM_PROVIDER 只能是 bailian 或 openai。")
    return settings
