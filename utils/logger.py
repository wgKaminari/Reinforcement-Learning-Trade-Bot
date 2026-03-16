"""
utils/logger.py
---------------
Централізований логер на базі loguru.
Виводить кольоровий лог в консоль та записує у файл.

Usage:
    from utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Старт бота")
    log.warning("Великий drawdown!")
    log.error("Помилка з'єднання")
"""

import sys
from pathlib import Path
from loguru import logger as _logger


# ── Кольорові формати для різних рівнів ──────────────────────────────────────

CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
)

FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "{name}:{line} | "
    "{message}"
)

# ── Setup ─────────────────────────────────────────────────────────────────────

_configured = False


def setup_logger(
    log_dir: str = "logs",
    level: str = "INFO",
    rotation: str = "1 day",
    retention: str = "30 days",
) -> None:
    """
    Ініціалізує глобальний логер.
    Викликається один раз при запуску програми.
    """
    global _configured
    if _configured:
        return

    # Видалити default handler
    _logger.remove()

    # ── Консоль ──────────────────────────────────────────────
    _logger.add(
        sys.stdout,
        format=CONSOLE_FORMAT,
        level=level,
        colorize=True,
        enqueue=True,         # thread-safe
    )

    # ── Файл (загальний) ──────────────────────────────────────
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    _logger.add(
        log_path / "bot_{time:YYYY-MM-DD}.log",
        format=FILE_FORMAT,
        level="DEBUG",        # Файл пише все
        rotation=rotation,
        retention=retention,
        compression="zip",
        enqueue=True,
        encoding="utf-8",
    )

    # ── Файл (тільки помилки) ─────────────────────────────────
    _logger.add(
        log_path / "errors.log",
        format=FILE_FORMAT,
        level="ERROR",
        rotation="1 week",
        retention="90 days",
        enqueue=True,
        encoding="utf-8",
    )

    _configured = True
    _logger.info("📝 Logger ініціалізований")


def get_logger(name: str):
    """
    Повертає logger з prefix для конкретного модуля.

    Usage:
        log = get_logger(__name__)
        log.info("повідомлення")
    """
    if not _configured:
        setup_logger()
    return _logger.bind(name=name)


# ── Спеціальні логери для торгових подій ─────────────────────────────────────

class TradeLogger:
    """Спеціалізований логер для торгових операцій."""

    def __init__(self):
        self._log = get_logger("TRADE")

    def order_opened(self, symbol: str, side: str, amount: float, price: float):
        self._log.info(
            f"📈 ВІДКРИТО | {symbol} | {side.upper()} | "
            f"Amount: {amount:.6f} | Price: {price:.2f}"
        )

    def order_closed(self, symbol: str, side: str, pnl: float, pnl_pct: float):
        emoji = "✅" if pnl >= 0 else "❌"
        self._log.info(
            f"{emoji} ЗАКРИТО | {symbol} | {side.upper()} | "
            f"PnL: {pnl:+.2f} USDT ({pnl_pct:+.2%})"
        )

    def risk_alert(self, message: str):
        self._log.warning(f"⚠️  RISK | {message}")

    def balance(self, total: float, available: float, in_position: float):
        self._log.info(
            f"💰 БАЛАНС | Total: {total:.2f} | "
            f"Free: {available:.2f} | In Position: {in_position:.2f}"
        )


trade_log = TradeLogger()


# ── Auto-setup при імпорті ────────────────────────────────────────────────────

setup_logger()


if __name__ == "__main__":
    log = get_logger(__name__)

    log.debug("Це DEBUG повідомлення")
    log.info("Це INFO повідомлення")
    log.warning("Це WARNING повідомлення")
    log.error("Це ERROR повідомлення")

    print("\n--- Trade Logger ---")
    trade_log.order_opened("BTC/USDT", "buy", 0.001, 65000.0)
    trade_log.order_closed("BTC/USDT", "sell", 32.5, 0.05)
    trade_log.risk_alert("Drawdown перевищує 10%!")
    trade_log.balance(1000.0, 350.0, 650.0)