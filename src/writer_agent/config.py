"""Application settings and strict per-role multi-model routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

AgentRole = Literal["planner", "researcher", "writer", "reviewer", "memory"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelRoute:
    """Resolved model endpoint for a specific agent role (no silent cross-gateway fallback)."""

    role: AgentRole
    provider: str
    model: str
    base_url: str
    api_key: str
    temperature: float
    max_tokens: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "mock"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""

    planner_model: str = "deepseek-reasoner"
    researcher_model: str = "deepseek-chat"
    writer_model: str = "deepseek-chat"
    reviewer_model: str = "deepseek-reasoner"
    memory_model: str = "deepseek-chat"

    planner_base_url: str = ""
    planner_api_key: str = ""
    reviewer_base_url: str = ""
    reviewer_api_key: str = ""

    app_host: str = "127.0.0.1"
    app_port: int = 8765
    runtime_dir: str = "data/runtime"
    kb_dir: str = "data/knowledge_bases"
    max_revisions: int = 2
    memory_enabled: bool = True

    kb_backend: str = "local"
    remote_mcp_url: str = ""
    remote_mcp_api_key: str = ""
    remote_mcp_dialect: str = "auto"
    remote_mcp_timeout: float = 30.0

    @property
    def runtime_path(self) -> Path:
        p = Path(self.runtime_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def kb_path(self) -> Path:
        p = Path(self.kb_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def app_db_path(self) -> Path:
        self.runtime_path.mkdir(parents=True, exist_ok=True)
        return self.runtime_path / "writer_agent.db"

    @property
    def checkpoint_db_path(self) -> Path:
        self.runtime_path.mkdir(parents=True, exist_ok=True)
        return self.runtime_path / "langgraph_checkpoints.db"

    def resolve_route(self, role: AgentRole, model_override: str | None = None) -> ModelRoute:
        """Resolve exact model & gateway for a role. Never silently falls back across gateways."""
        role_map = {
            "planner": (
                self.planner_model,
                self.planner_base_url or self.llm_base_url,
                self.planner_api_key or self.llm_api_key,
                0.2,
                1600,
            ),
            "researcher": (
                self.researcher_model,
                self.llm_base_url,
                self.llm_api_key,
                0.1,
                1200,
            ),
            "writer": (
                self.writer_model,
                self.llm_base_url,
                self.llm_api_key,
                0.4,
                3200,
            ),
            "reviewer": (
                self.reviewer_model,
                self.reviewer_base_url or self.llm_base_url,
                self.reviewer_api_key or self.llm_api_key,
                0.0,
                1600,
            ),
            "memory": (
                self.memory_model,
                self.llm_base_url,
                self.llm_api_key,
                0.1,
                1000,
            ),
        }
        model, base_url, api_key, temp, max_tokens = role_map[role]
        resolved_model = (model_override or model).strip()
        if self.llm_provider == "openai" and not api_key:
            raise RuntimeError(
                f"LLM_PROVIDER=openai requires an API key for role '{role}' "
                "(no silent cross-gateway fallback allowed)."
            )
        return ModelRoute(
            role=role,
            provider=self.llm_provider,
            model=resolved_model,
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            temperature=temp,
            max_tokens=max_tokens,
        )


settings = Settings()
