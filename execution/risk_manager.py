"""
execution/risk_manager.py
-------------------------
Risk Manager — жорсткий захисний шар між агентом та реальним ринком.
Перевіряє кожну дію перед відправкою на біржу.

Usage:
    from execution.risk_manager import RiskManager
    rm = RiskManager(initial_balance=1000.0)
    approved_action, reason = rm.validate(action, balance_info)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, date
from pathlib import Path

import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg
from utils.logger import get_logger, trade_log

log = get_logger(__name__)


@dataclass
class RiskState:
    """Поточний стан ризику для одного торгового дня."""
    date:              date  = field(default_factory=date.today)
    daily_pnl:         float = 0.0
    daily_trades:      int   = 0
    peak_value:        float = 0.0
    consecutive_losses: int  = 0
    is_halted:         bool  = False
    halt_reason:       str   = ""


class RiskManager:
    """
    Перевіряє кожну торгову дію на відповідність risk rules.

    Hard Limits (не можна відключити):
        - max_position_pct:  Макс. розмір позиції (95% для Spot)
        - max_daily_loss:    Зупинка при -5% за день
        - max_drawdown:      Аварійне закриття при -15% від піку
        - min_balance:       Зупинка якщо залишок < 20% від старту

    Soft Limits (попередження):
        - consecutive_losses: Попередження після 3 збиткових угод поспіль
    """

    def __init__(
        self,
        initial_balance:   float = 1000.0,
        max_position_pct:  float | None = None,
        max_daily_loss:    float | None = None,
        max_drawdown:      float | None = None,
        min_balance_pct:   float | None = None,
        max_daily_trades:  int = 50,
    ):
        self.initial_balance  = initial_balance
        self.max_position_pct = max_position_pct  or cfg.risk.max_position_pct
        self.max_daily_loss   = max_daily_loss    or cfg.risk.max_daily_loss_pct
        self.max_drawdown     = max_drawdown      or cfg.risk.max_drawdown_pct
        self.min_balance_pct  = min_balance_pct   or cfg.risk.min_balance_pct
        self.max_daily_trades = max_daily_trades

        self._state = RiskState(peak_value=initial_balance)
        self._trade_log: list[dict] = []

        log.info(
            f"RiskManager | balance: ${initial_balance:.2f} | "
            f"max_pos: {self.max_position_pct:.0%} | "
            f"max_dd: {self.max_drawdown:.0%} | "
            f"max_daily_loss: {self.max_daily_loss:.0%}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Main validation
    # ─────────────────────────────────────────────────────────────────────────

    def validate(
        self,
        target_position:  float,
        current_position: float,
        portfolio_value:  float,
    ) -> tuple[float, str]:
        """
        Перевіряє та коригує target_position згідно з risk rules.

        Args:
            target_position:  Дія від агента [0, 1]
            current_position: Поточна позиція [0, 1]
            portfolio_value:  Поточна вартість портфелю (USDT)

        Returns:
            (approved_position, reason)
            approved_position: скоригована позиція [0, 1]
            reason: пояснення якщо позиція скоригована
        """
        self._refresh_daily(portfolio_value)

        # ── 1. Emergency halt ─────────────────────────────────
        if self._state.is_halted:
            return 0.0, f"HALTED: {self._state.halt_reason}"

        # ── 2. Min balance check ──────────────────────────────
        min_balance = self.initial_balance * self.min_balance_pct
        if portfolio_value < min_balance:
            self._halt(f"Balance ${portfolio_value:.2f} < min ${min_balance:.2f}")
            return 0.0, self._state.halt_reason

        # ── 3. Max drawdown check ─────────────────────────────
        self._state.peak_value = max(self._state.peak_value, portfolio_value)
        current_dd = (self._state.peak_value - portfolio_value) / self._state.peak_value
        if current_dd > self.max_drawdown:
            self._halt(f"Drawdown {current_dd:.1%} перевищує ліміт {self.max_drawdown:.1%}")
            return 0.0, self._state.halt_reason

        # ── 4. Daily loss check ───────────────────────────────
        daily_return = self._state.daily_pnl / max(self.initial_balance, 1)
        if daily_return < -self.max_daily_loss:
            reason = f"Денний збиток {daily_return:.1%} перевищує ліміт"
            trade_log.risk_alert(reason)
            return 0.0, reason

        # ── 5. Max daily trades ───────────────────────────────
        if self._state.daily_trades >= self.max_daily_trades:
            return current_position, f"Ліміт денних угод ({self.max_daily_trades}) досягнутий"

        # ── 6. Position size clamp ────────────────────────────
        approved = np.clip(target_position, 0.0, self.max_position_pct)
        if approved != target_position:
            log.debug(f"Position clipped: {target_position:.3f} → {approved:.3f}")
            return float(approved), f"Позиція обмежена до {self.max_position_pct:.0%}"

        # ── 7. Consecutive losses warning ─────────────────────
        if self._state.consecutive_losses >= 3:
            # Обмежуємо розмір позиції після 3 збитків поспіль
            reduced = approved * 0.5
            log.warning(f"3+ збитки поспіль — зменшуємо позицію до {reduced:.1%}")
            return float(reduced), "Позиція зменшена через consecutive losses"

        return float(approved), "OK"

    # ─────────────────────────────────────────────────────────────────────────
    # Trade recording
    # ─────────────────────────────────────────────────────────────────────────

    def record_trade(
        self,
        action:          str,
        amount_usdt:     float,
        price:           float,
        portfolio_value: float,
        pnl:             float = 0.0,
    ) -> None:
        """Записує угоду для tracking daily stats."""
        self._state.daily_trades += 1
        self._state.daily_pnl   += pnl

        if pnl < 0:
            self._state.consecutive_losses += 1
        elif pnl > 0:
            self._state.consecutive_losses = 0

        self._trade_log.append({
            "time":      datetime.now().isoformat(),
            "action":    action,
            "amount":    amount_usdt,
            "price":     price,
            "value":     portfolio_value,
            "pnl":       pnl,
        })

        trade_log.order_opened(cfg.trading.symbol, action, amount_usdt / price, price)

    def record_pnl(self, pnl: float) -> None:
        """Оновлює денний P&L."""
        self._state.daily_pnl += pnl

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _halt(self, reason: str) -> None:
        """Зупиняє торгівлю."""
        self._state.is_halted   = True
        self._state.halt_reason = reason
        trade_log.risk_alert(f"🚨 ТОРГІВЛЯ ЗУПИНЕНА: {reason}")

    def resume(self) -> None:
        """Відновлює торгівлю після ручного підтвердження."""
        self._state.is_halted   = False
        self._state.halt_reason = ""
        log.info("✅ Торгівля відновлена вручну")

    def _refresh_daily(self, portfolio_value: float) -> None:
        """Скидає денні лічильники о опівночі."""
        today = date.today()
        if self._state.date != today:
            log.info(f"Новий день ({today}) — скидаємо денні ліміти")
            self._state.date          = today
            self._state.daily_pnl     = 0.0
            self._state.daily_trades  = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        """Повертає поточний статус ризику."""
        return {
            "is_halted":           self._state.is_halted,
            "halt_reason":         self._state.halt_reason,
            "daily_pnl":           self._state.daily_pnl,
            "daily_trades":        self._state.daily_trades,
            "consecutive_losses":  self._state.consecutive_losses,
            "peak_value":          self._state.peak_value,
            "total_trades":        len(self._trade_log),
        }

    def print_status(self) -> None:
        s = self.get_status()
        print("\n=== Risk Manager Status ===")
        print(f"  Halted:       {'🔴 YES — ' + s['halt_reason'] if s['is_halted'] else '🟢 NO'}")
        print(f"  Daily PnL:    ${s['daily_pnl']:+.2f}")
        print(f"  Daily Trades: {s['daily_trades']}")
        print(f"  Consec Loss:  {s['consecutive_losses']}")
        print(f"  Peak Value:   ${s['peak_value']:.2f}")


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Risk Manager Test ===\n")

    rm = RiskManager(initial_balance=1000.0)

    tests = [
        # (target, current, value, expected)
        (0.8,  0.0,  1000.0, "Normal buy"),
        (1.5,  0.8,  1000.0, "Clip to max_position"),
        (0.0,  0.8,   950.0, "Normal sell"),
        (0.5,  0.0,   195.0, "Min balance breach → halt"),
    ]

    for target, current, value, desc in tests:
        approved, reason = rm.validate(target, current, value)
        print(f"  {desc}")
        print(f"    Input:    target={target:.1f} | value=${value:.0f}")
        print(f"    Output:   approved={approved:.3f} | reason='{reason}'\n")

    rm.print_status()
    print("\n✅ RiskManager готовий!")