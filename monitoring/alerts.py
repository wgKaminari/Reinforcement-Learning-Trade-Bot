"""
monitoring/alerts.py
--------------------
Telegram сповіщення про торгові події.
Надсилає alerts при: відкритті/закритті позиції, drawdown, зупинці бота.

Usage:
    from monitoring.alerts import TelegramAlerter
    alerter = TelegramAlerter()
    alerter.trade_opened("BTC/USDT", "BUY", 0.001, 65000, 1050.0)
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import secrets
from utils.logger import get_logger

log = get_logger(__name__)


class TelegramAlerter:
    """
    Відправляє Telegram повідомлення через Bot API.

    Налаштування:
        1. Створи бота через @BotFather → отримай BOT_TOKEN
        2. Напиши боту /start → отримай CHAT_ID через @userinfobot
        3. Заповни config/secrets.yaml
    """

    def __init__(self):
        self._token   = secrets.get_nested("telegram", "bot_token",  default="")
        self._chat_id = secrets.get_nested("telegram", "chat_id",    default="")
        self._enabled = bool(self._token and self._chat_id and
                             self._token != "YOUR_TELEGRAM_BOT_TOKEN")

        if self._enabled:
            log.info("✅ Telegram alerts увімкнені")
        else:
            log.info("⚠️  Telegram alerts вимкнені (заповни secrets.yaml)")

    # ─────────────────────────────────────────────────────────────────────────
    # Alert types
    # ─────────────────────────────────────────────────────────────────────────

    def trade_opened(
        self,
        symbol:  str,
        side:    str,
        amount:  float,
        price:   float,
        balance: float,
    ) -> None:
        emoji = "📈" if side.upper() == "BUY" else "📉"
        msg   = (
            f"{emoji} *Trade Opened*\n"
            f"Symbol: `{symbol}`\n"
            f"Side: `{side.upper()}`\n"
            f"Amount: `{amount:.6f}`\n"
            f"Price: `${price:,.2f}`\n"
            f"Balance: `${balance:,.2f}`\n"
            f"_Time: {datetime.now().strftime('%H:%M:%S')}_"
        )
        self._send(msg)

    def trade_closed(
        self,
        symbol:  str,
        pnl:     float,
        pnl_pct: float,
        balance: float,
    ) -> None:
        emoji = "✅" if pnl >= 0 else "❌"
        msg   = (
            f"{emoji} *Trade Closed*\n"
            f"Symbol: `{symbol}`\n"
            f"PnL: `${pnl:+.2f}` (`{pnl_pct:+.2%}`)\n"
            f"Balance: `${balance:,.2f}`\n"
            f"_Time: {datetime.now().strftime('%H:%M:%S')}_"
        )
        self._send(msg)

    def risk_alert(self, reason: str, balance: float) -> None:
        msg = (
            f"⚠️ *Risk Alert*\n"
            f"{reason}\n"
            f"Balance: `${balance:,.2f}`\n"
            f"_Time: {datetime.now().strftime('%H:%M:%S')}_"
        )
        self._send(msg)

    def bot_started(self, mode: str, balance: float) -> None:
        msg = (
            f"🚀 *Bot Started*\n"
            f"Mode: `{mode}`\n"
            f"Balance: `${balance:,.2f}`\n"
            f"_Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}_"
        )
        self._send(msg)

    def bot_stopped(self, reason: str = "Manual") -> None:
        msg = (
            f"🛑 *Bot Stopped*\n"
            f"Reason: `{reason}`\n"
            f"_Time: {datetime.now().strftime('%H:%M:%S')}_"
        )
        self._send(msg)

    def daily_summary(
        self,
        total_return: float,
        daily_return: float,
        n_trades:     int,
        balance:      float,
    ) -> None:
        emoji = "📈" if daily_return >= 0 else "📉"
        msg   = (
            f"{emoji} *Daily Summary*\n"
            f"Daily PnL: `{daily_return:+.2%}`\n"
            f"Total Return: `{total_return:+.2%}`\n"
            f"Trades today: `{n_trades}`\n"
            f"Balance: `${balance:,.2f}`\n"
            f"_Date: {datetime.now().strftime('%Y-%m-%d')}_"
        )
        self._send(msg)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal sender
    # ─────────────────────────────────────────────────────────────────────────

    def _send(self, text: str) -> None:
        """Відправляє повідомлення асинхронно."""
        if not self._enabled:
            log.debug(f"[Telegram disabled] {text[:80]}...")
            return
        try:
            asyncio.run(self._async_send(text))
        except Exception as e:
            log.warning(f"Telegram send failed: {e}")

    async def _async_send(self, text: str) -> None:
        try:
            from telegram import Bot
            bot = Bot(token=self._token)
            await bot.send_message(
                chat_id=self._chat_id,
                text=text,
                parse_mode="Markdown",
            )
        except ImportError:
            log.warning("python-telegram-bot не встановлений: pip install python-telegram-bot")
        except Exception as e:
            log.warning(f"Telegram error: {e}")


# ── Singleton ─────────────────────────────────────────────────────────────────

alerter = TelegramAlerter()


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Telegram Alerts Test ===\n")
    a = TelegramAlerter()
    print(f"Enabled: {a._enabled}")

    if a._enabled:
        a.bot_started("PAPER", 1000.0)
        print("✅ Тест повідомлення відправлено!")
    else:
        print("⚠️  Заповни config/secrets.yaml для тестування")
        print("   telegram.bot_token: 'YOUR_TOKEN'")
        print("   telegram.chat_id:   'YOUR_CHAT_ID'")