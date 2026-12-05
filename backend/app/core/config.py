from typing import List, Union
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
import json
from pydantic import model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]
ROOT_ENV_FILE = PROJECT_ROOT / ".env"
BACKEND_ENV_FILE = BACKEND_ROOT / ".env"
ENV_FILE = ROOT_ENV_FILE if ROOT_ENV_FILE.is_file() else BACKEND_ENV_FILE


class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Tutor Assistant API"
    API_V1_STR: str = "/api/v1"
    # Fail closed when deploy-time environment configuration is omitted.
    ENVIRONMENT: str = "production"
    LOG_LEVEL: str = "INFO"
    REQUEST_TIMEOUT_SECONDS: float = 120.0
    MAX_REQUEST_BODY_BYTES: int = 27_000_000

    # CORS configuration
    BACKEND_CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, str) and v.startswith("["):
            return json.loads(v)
        elif isinstance(v, list):
            return v
        return []

    # Supabase credentials (server-side)
    SUPABASE_URL: str | None = None
    SUPABASE_ANON_KEY: str | None = None
    SUPABASE_DB_URL: str | None = None
    SUPABASE_SERVICE_ROLE_KEY: str | None = None
    SUPABASE_JWT_SECRET: str | None = None
    SUPABASE_AUTH_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0, le=60)

    # PostgreSQL Database URL (Supabase PostgreSQL / asyncpg)
    DATABASE_URL: str | None = None
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 5
    DB_POOL_TIMEOUT_SECONDS: float = 30.0
    # Optional integration-test database; server-side secret, never client exposed.
    RLS_TEST_DATABASE_URL: str | None = None

    # Storage settings
    STORAGE_BUCKET_NAME: str = "documents"
    MAX_FILE_SIZE_BYTES: int = 26214400  # 25 MB

    # Optional Phase 5 system tools. Executables may be absolute paths or PATH names.
    TESSERACT_CMD: str | None = None
    TESSERACT_LANGUAGES: str = "vie+eng"
    LIBREOFFICE_CMD: str = "soffice"
    LIBREOFFICE_TIMEOUT_SECONDS: int = 60

    # Phase 6: BGE-M3 Embedding and pgvector configuration
    DEVICE_MODE: str = "auto"  # auto | cuda | cpu; auto uses Modal GPU when configured, then local CPU
    GPU_FALLBACK_ENABLED: bool = True
    MODAL_INFERENCE_URL: str | None = None
    MODAL_INFERENCE_TOKEN: str | None = None
    # Backend end-to-end deadline includes scheduling and network overhead.
    GPU_WORKER_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=120)
    # Must match the timeout applied when deploying the Modal GPU function.
    MODAL_GPU_FUNCTION_TIMEOUT_SECONDS: float = Field(default=90.0, ge=60, le=120)
    # Bounded allowance for Modal scheduling, cold start, and response delivery.
    GPU_MODAL_OVERHEAD_ALLOWANCE_SECONDS: float = Field(default=30.0, ge=0, le=60)
    CPU_FALLBACK_TIMEOUT_SECONDS: float = Field(default=180.0, gt=0, le=600)
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    EMBEDDING_DIMENSION: int = 1024
    EMBEDDING_BATCH_SIZE: int = 16
    EMBEDDING_DEVICE: str = "cpu"  # cpu (default) | auto | cuda
    EMBEDDING_MODEL_CACHE_DIR: Path | None = None
    EMBEDDING_NORMALIZE: bool = True
    AUTO_EMBED_AFTER_INGESTION: bool = True
    PREWARM_MODELS: bool = False
    LOCAL_SHARED_MODELS: bool = False
    LOCAL_MODEL_API_URL: str = "http://backend:8000"
    LOCAL_MODEL_MAX_TOKENS: int = Field(default=512, ge=128, le=1024)

    # Phase 7: Hybrid Retrieval + Cross-Encoder Reranking configuration
    DENSE_TOP_K: int = 25
    LEXICAL_TOP_K: int = 25
    RRF_K: int = 60
    CANDIDATE_POOL_SIZE: int = 30
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_BATCH_SIZE: int = 16
    RERANKER_DEVICE: str = "cpu"  # cpu (default) | auto | cuda
    RERANKER_MODEL_CACHE_DIR: Path | None = None
    RERANK_TOP_K: int = 5
    RELEVANCE_THRESHOLD: float = 0.35
    USE_MOCK_RERANKER: bool = False

    # Fast / Quality Path V1 retrieval routing
    RETRIEVAL_ROUTING_MODE: str = "adaptive"  # always_fast | always_quality | adaptive
    ROUTER_RRF_SCORE_THRESHOLD: float = 0.0327  # Calibrated for RRF (k=60) dual-consensus top-1
    ROUTER_SCORE_GAP_THRESHOLD: float = 0.0005  # Calibrated for RRF rank 1 vs rank 2 margin

    # Phase 8: LLM Provider and Grounded Generation
    LLM_PROVIDER: str = "gemini"  # gemini | mock
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_THINKING_LEVEL: str = "medium"
    # User-facing chat answers use a separate larger budget; internal/non-chat
    # generation (including document summaries) continues to use LLM_MAX_OUTPUT_TOKENS.
    CHAT_MAX_OUTPUT_TOKENS: int = Field(default=8192, ge=128, le=8192)
    LLM_MAX_OUTPUT_TOKENS: int = Field(default=2048, ge=128, le=8192)
    LLM_STREAMING_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0)
    # Bounded automatic continuation when generation halts with finish_reason=MAX_TOKENS.
    LLM_MAX_CONTINUATION_ATTEMPTS: int = Field(default=3, ge=0, le=5)
    LLM_CONTINUATION_TAIL_CHARS: int = Field(default=6000, ge=500, le=24000)
    DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET: int = Field(default=12000, ge=1000, le=100000)
    # 1024 absorbs Gemini medium thinking tokens + dense map/reduce notes while
    # keeping worst-case continued segments (<= 4096) packable inside the 9000-token input budget.
    DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS: int = Field(default=1024, ge=128, le=2048)

    # Phase 9: Web Search Fallback via Tavily Search API
    WEB_SEARCH_FALLBACK_ENABLED: bool = True
    # Maximum number of web sources to surface in citation metadata and pass to Gemini context
    WEB_SEARCH_MAX_SOURCES: int = 5
    # Minimum rerank score that the top-1 retrieved chunk must achieve for the evidence
    # to be considered "answerable" (not just topically adjacent). Chunks that pass
    # RELEVANCE_THRESHOLD (0.35) but fall below this bar indicate the corpus has
    # related material but cannot actually answer the query — triggering web fallback.
    # Cross-Encoder scores for truly answerable chunks are typically ≥ 0.6;
    # for topically adjacent but non-answerable chunks they cluster 0.35–0.55.
    MIN_ANSWERABLE_RERANK_SCORE: float = 0.55

    # Tavily Search API (server-side — NEVER expose to frontend)
    TAVILY_API_KEY: str | None = None
    # Maximum number of results fetched from Tavily per query (capped by WEB_SEARCH_MAX_SOURCES)
    TAVILY_MAX_RESULTS: int = 5
    # Timeout in seconds for a single Tavily HTTP request
    WEB_SEARCH_TIMEOUT_SECONDS: float = 10.0

    # Phase 9.1: terminate symbolic computation rather than blocking chat indefinitely.
    MATH_SOLVER_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0, le=30)

    @model_validator(mode="after")
    def validate_production_configuration(self):
        """Fail early for missing production settings while keeping local startup flexible."""
        required_gpu_caller_timeout = (
            self.MODAL_GPU_FUNCTION_TIMEOUT_SECONDS + self.GPU_MODAL_OVERHEAD_ALLOWANCE_SECONDS
        )
        if self.GPU_WORKER_TIMEOUT_SECONDS < required_gpu_caller_timeout:
            raise ValueError(
                "GPU_WORKER_TIMEOUT_SECONDS must be at least "
                "MODAL_GPU_FUNCTION_TIMEOUT_SECONDS plus GPU_MODAL_OVERHEAD_ALLOWANCE_SECONDS"
            )
        if self.LOCAL_SHARED_MODELS and self.ENVIRONMENT.lower() != "development":
            raise ValueError("LOCAL_SHARED_MODELS is restricted to development")
        if self.ENVIRONMENT.lower() in {"production", "prod"}:
            missing = []
            if not self.SUPABASE_URL:
                missing.append("SUPABASE_URL")
            if not self.SUPABASE_ANON_KEY:
                missing.append("SUPABASE_ANON_KEY")
            if not (self.SUPABASE_DB_URL or self.DATABASE_URL):
                missing.append("SUPABASE_DB_URL (or DATABASE_URL)")
            if self.LLM_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
                missing.append("GEMINI_API_KEY")
            if self.WEB_SEARCH_FALLBACK_ENABLED and not self.TAVILY_API_KEY:
                missing.append("TAVILY_API_KEY")
            if not self.BACKEND_CORS_ORIGINS:
                missing.append("BACKEND_CORS_ORIGINS")
            if missing:
                raise ValueError("Missing required production configuration: " + ", ".join(missing))
            if any(origin.strip() == "*" for origin in self.BACKEND_CORS_ORIGINS):
                raise ValueError("Wildcard CORS origins are not allowed in production")
            if any("localhost" in origin or "127.0.0.1" in origin for origin in self.BACKEND_CORS_ORIGINS):
                raise ValueError("Production CORS must use explicit deployed frontend origins")
        return self

    @property
    def resolved_database_url(self) -> str | None:
        return self.SUPABASE_DB_URL or self.DATABASE_URL



    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
