"""Configuration loader — merges config.yaml with config.local.yaml."""

from __future__ import annotations
import os
import re
from pathlib import Path
from typing import Any

import yaml


def _expand_env_vars(value: Any) -> Any:
    """Replace ${VAR_NAME} placeholders with environment variable values."""
    if isinstance(value, str):
        return re.sub(
            r"\$\{([^}]+)\}",
            lambda m: os.environ.get(m.group(1), m.group(0)),
            value,
        )
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    return value


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def load_config(root: Path | None = None) -> dict:
    """
    Load configuration from config.yaml, optionally overridden by config.local.yaml.
    Environment variable placeholders (${VAR}) are expanded automatically.
    """
    if root is None:
        root = Path(__file__).parent.parent

    base_path = root / "config.yaml"
    local_path = root / "config.local.yaml"

    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")

    with open(base_path) as f:
        config = yaml.safe_load(f)

    if local_path.exists():
        with open(local_path) as f:
            local = yaml.safe_load(f) or {}
        config = _deep_merge(config, local)

    return _expand_env_vars(config)


class HaloConfig:
    """Typed accessor for the merged config dict."""

    def __init__(self, raw: dict):
        self._raw = raw

    @classmethod
    def load(cls, root: Path | None = None) -> "HaloConfig":
        return cls(load_config(root))

    # ── LLM ──────────────────────────────────────────────────────────────────
    @property
    def llm_provider(self) -> str:
        return self._raw["llm"]["provider"]

    @property
    def llm_config(self) -> dict:
        return self._raw["llm"][self.llm_provider]

    @property
    def hf_api_key(self) -> str:
        return self._raw["llm"]["huggingface"]["api_key"]

    @property
    def hf_base_url(self) -> str:
        return self._raw["llm"]["huggingface"]["base_url"]

    @property
    def default_models(self) -> list[str]:
        return self.llm_config.get("default_models", [])

    # ── Optimizer ─────────────────────────────────────────────────────────────
    @property
    def mu(self) -> float:
        return self._raw["optimizer"]["mu"]

    @property
    def lambda_(self) -> float:
        return self._raw["optimizer"]["lambda_"]

    @property
    def max_frontier_size(self) -> int:
        return self._raw["optimizer"]["max_frontier_size"]

    @property
    def model_load_penalty(self) -> float:
        return self._raw["optimizer"]["model_load_penalty_seconds"]

    # ── Processor ─────────────────────────────────────────────────────────────
    @property
    def gpu_workers(self) -> int:
        return self._raw["processor"]["gpu_workers"]

    @property
    def cpu_workers(self) -> int:
        return self._raw["processor"]["cpu_workers"]

    @property
    def request_coalescing(self) -> bool:
        return self._raw["processor"]["request_coalescing"]

    # ── Database ──────────────────────────────────────────────────────────────
    @property
    def db_provider(self) -> str:
        return self._raw["database"]["provider"]

    @property
    def db_path(self) -> str:
        return self._raw["database"]["sqlite"]["path"]

    # ── Metrics ───────────────────────────────────────────────────────────────
    @property
    def log_level(self) -> str:
        return self._raw["metrics"]["log_level"]

    @property
    def trace_epochs(self) -> bool:
        return self._raw["metrics"]["trace_epochs"]
