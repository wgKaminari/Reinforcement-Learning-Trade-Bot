"""
config/settings.py
------------------
Централізований завантажувач конфігурації.
Об'єднує config.yaml + secrets.yaml в один об'єкт.

Usage:
    from config.settings import cfg, secrets
    print(cfg.trading.symbol)       # BTC/USDT
    print(secrets.binance.api_key)  # ключ
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


# ── Helpers ──────────────────────────────────────────────────────────────────

class DotDict(dict):
    """
    Dict з dot-notation доступом.
    cfg["trading"]["symbol"]  →  cfg.trading.symbol
    """
    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
            if isinstance(val, dict):
                return DotDict(val)
            return val
        except KeyError:
            raise AttributeError(f"Config key '{key}' not found")

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_nested(self, *keys: str, default: Any = None) -> Any:
        """cfg.get_nested('agent', 'learning_rate', default=3e-4)"""
        val = self
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val


def _load_yaml(path: Path) -> dict:
    """Завантажує YAML файл і повертає dict."""
    if not path.exists():
        logger.warning(f"Config file not found: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, override: dict) -> dict:
    """Рекурсивно мержить два словники (override перезаписує base)."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ── Paths ─────────────────────────────────────────────────────────────────────

CONFIG_DIR = Path(__file__).parent
PROJECT_ROOT = CONFIG_DIR.parent

CONFIG_PATH  = CONFIG_DIR / "config.yaml"
SECRETS_PATH = CONFIG_DIR / "secrets.yaml"

# ── Load ─────────────────────────────────────────────────────────────────────

def load_config() -> DotDict:
    """Завантажує та повертає основний конфіг."""
    raw = _load_yaml(CONFIG_PATH)
    return DotDict(raw)


def load_secrets() -> DotDict:
    """Завантажує та повертає секрети (API ключі)."""
    raw = _load_yaml(SECRETS_PATH)
    return DotDict(raw)


def load_merged() -> DotDict:
    """
    Повертає злитий конфіг (config + secrets).
    Secrets перезаписують однойменні ключі з config.
    """
    base    = _load_yaml(CONFIG_PATH)
    secrets = _load_yaml(SECRETS_PATH)
    merged  = _deep_merge(base, secrets)
    return DotDict(merged)


# ── Singleton instances ───────────────────────────────────────────────────────

cfg     = load_config()     # Основний конфіг (без секретів)
secrets = load_secrets()    # Тільки секрети


# ── Utility functions ─────────────────────────────────────────────────────────

def get_device() -> str:
    """Повертає 'cuda' або 'cpu' залежно від конфігу та доступності GPU."""
    import torch
    if cfg.get_nested("gpu", "enabled", default=True) and torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb  = torch.cuda.get_device_properties(0).total_memory // 1024 // 1024
        logger.info(f"🖥️  GPU: {gpu_name} | VRAM: {vram_mb} MB | Device: {device}")
    else:
        device = "cpu"
        logger.info(f"🖥️  GPU недоступний, використовую CPU")
    return device


def get_project_root() -> Path:
    """Повертає Path до кореня проекту."""
    return PROJECT_ROOT


def validate_secrets() -> bool:
    """Перевіряє що API ключі заповнені (не placeholder)."""
    placeholders = {"YOUR_BINANCE_API_KEY_HERE", "", None}

    api_key = secrets.get_nested("binance", "api_key")
    if api_key in placeholders:
        logger.warning("⚠️  Binance API key не заповнений у secrets.yaml")
        return False

    api_secret = secrets.get_nested("binance", "api_secret")
    if api_secret in placeholders:
        logger.warning("⚠️  Binance API secret не заповнений у secrets.yaml")
        return False

    logger.info("✅ Secrets валідні")
    return True


# ── Quick check при імпорті ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== CONFIG ===")
    print(f"Symbol:     {cfg.trading.symbol}")
    print(f"Timeframe:  {cfg.trading.timeframe}")
    print(f"Mode:       {cfg.project.mode}")
    print(f"Algorithm:  {cfg.agent.algorithm}")
    print(f"Batch size: {cfg.agent.batch_size}")

    print("\n=== GPU ===")
    device = get_device()
    print(f"Device: {device}")

    print("\n=== SECRETS ===")
    valid = validate_secrets()
    print(f"Secrets valid: {valid}")