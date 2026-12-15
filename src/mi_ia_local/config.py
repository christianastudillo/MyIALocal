"""Configuración central de Mi IA Local."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def default_base_dir() -> Path:
    env_dir = os.environ.get("MI_IA_BASE_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    """Rutas y parámetros principales del asistente local."""

    base_dir: Path = field(default_factory=default_base_dir)
    ollama_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
    )
    ollama_embed_model: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    )
    num_ctx: int = field(
        default_factory=lambda: int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
    )
    history_limit: int = 12
    max_upload_mb: int = 20
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def docs_dir(self) -> Path:
        return self.data_dir / "docs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "memory.db"

    @property
    def nn_checkpoint_path(self) -> Path:
        return self.models_dir / "intent_net.pt"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
