"""
execution/order_manager.py
--------------------------
Оркеструє виконання ордерів: Agent Action → Risk Check → Exchange Order.
Зберігає стан позиції та синхронізується з біржею.

Usage:
    from execution.order_manager import OrderManager
    om = OrderManager(exchange, risk_manager)
    om.execute(target_position=0.6)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg
from execution.exchange import BinanceExchange
from execution.risk_manager import RiskManager
from utils.logger import get_logger, trade_log

log = get_logger(__name__)


class OrderManager:
    """
    Перетворює target_position агента у реальні ордери на біржі.

    Логіка:
        1. Отримуємо target_position від агента [0, 1]
        2. Risk Manager перевіряє та може скоригувати
        3. Розраховуємо delta (скільки BTC купити/продати)
        4. Якщо delta > мінімальний поріг → розміщуємо ордер
        5. Чекаємо підтвердження та оновлюємо стан
    """

    MIN_TRADE_USDT  = 10.0    # Мінімум $10 на угоду (Binance limit)
    WAIT_FILL_SEC   = 5       # Секунди очікування заповнення лімітного ордеру
    POSITION_THRESHOLD = 0.02 # Мінімальна зміна позиції (2%) для торгівлі

    def __init__(
        self,
        exchange:     BinanceExchange,
        risk_manager: RiskManager,
    ):
        self.exchange     = exchange
        self.risk         = risk_manager

        # Синхронізуємо стан з біржею
        self._sync_state()

    # ─────────────────────────────────────────────────────────────────────────
    # Main execution
    # ─────────────────────────────────────────────────────────────────────────

    def execute(self, target_position: float) -> dict:
        """
        Основний метод — виконує торгову дію.

        Args:
            target_position: Бажана позиція від агента [0, 1]
                             0.0 = все в USDT (нема BTC)
                             1.0 = все в BTC

        Returns:
            dict з результатом виконання
        """
        # ── 1. Отримуємо поточний стан ───────────────────────
        balance  = self.exchange.get_balance()
        price    = balance["btc_price"]
        pv       = balance["total_usdt"]
        position = balance["position_pct"]

        # ── 2. Risk check ────────────────────────────────────
        approved, reason = self.risk.validate(target_position, position, pv)

        if reason != "OK":
            log.warning(f"Risk: {reason} | target={target_position:.3f} → approved={approved:.3f}")

        # ── 3. Розраховуємо delta ────────────────────────────
        delta = approved - position

        if abs(delta) < self.POSITION_THRESHOLD:
            return {
                "action":   "hold",
                "reason":   f"delta={delta:.3f} < threshold",
                "position": position,
                "value":    pv,
            }

        # ── 4. Розраховуємо суму угоди ───────────────────────
        trade_value_usdt = abs(delta) * pv

        if trade_value_usdt < self.MIN_TRADE_USDT:
            return {
                "action":   "skip",
                "reason":   f"trade_value=${trade_value_usdt:.2f} < min=${self.MIN_TRADE_USDT}",
                "position": position,
                "value":    pv,
            }

        # ── 5. Виконуємо ордер ────────────────────────────────
        if delta > 0:
            result = self._buy(trade_value_usdt, price, balance)
        else:
            result = self._sell(trade_value_usdt, price, balance)

        # ── 6. Оновлюємо стан після угоди ────────────────────
        if result.get("success"):
            self.risk.record_trade(
                action=result["action"],
                amount_usdt=trade_value_usdt,
                price=price,
                portfolio_value=pv,
            )

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Buy / Sell
    # ─────────────────────────────────────────────────────────────────────────

    def _buy(self, usdt_amount: float, price: float, balance: dict) -> dict:
        """Купує BTC на вказану суму USDT."""
        usdt_available = balance["USDT_free"]

        # Не витрачаємо більше ніж є (з невеликим запасом на комісію)
        usdt_to_spend = min(usdt_amount, usdt_available * 0.995)
        btc_to_buy    = usdt_to_spend / price

        if usdt_to_spend < self.MIN_TRADE_USDT:
            return {"action": "buy", "success": False,
                    "reason": f"Недостатньо USDT: ${usdt_to_spend:.2f}"}

        log.info(f"BUY: ${usdt_to_spend:.2f} USDT → {btc_to_buy:.6f} BTC @ ${price:,.2f}")

        order = self.exchange.place_market_order("buy", btc_to_buy)

        if order:
            filled = float(order.get("filled", btc_to_buy))
            cost   = float(order.get("cost", usdt_to_spend))
            avg_p  = cost / filled if filled > 0 else price

            trade_log.order_opened(cfg.trading.symbol, "BUY", filled, avg_p)
            return {
                "action":      "buy",
                "success":     True,
                "btc_amount":  filled,
                "usdt_spent":  cost,
                "avg_price":   avg_p,
                "order_id":    order.get("id"),
            }
        return {"action": "buy", "success": False, "reason": "Order failed"}

    def _sell(self, usdt_amount: float, price: float, balance: dict) -> dict:
        """Продає BTC на вказану суму USDT."""
        btc_available = balance["BTC_free"]
        btc_to_sell   = min(usdt_amount / price, btc_available * 0.999)

        if btc_to_sell * price < self.MIN_TRADE_USDT:
            return {"action": "sell", "success": False,
                    "reason": f"Сума продажу ${btc_to_sell * price:.2f} < мінімум"}

        log.info(f"SELL: {btc_to_sell:.6f} BTC → ${btc_to_sell * price:.2f} USDT @ ${price:,.2f}")

        order = self.exchange.place_market_order("sell", btc_to_sell)

        if order:
            filled   = float(order.get("filled", btc_to_sell))
            proceeds = float(order.get("cost", btc_to_sell * price))
            avg_p    = proceeds / filled if filled > 0 else price

            trade_log.order_closed(cfg.trading.symbol, "SELL", proceeds - usdt_amount,
                                   (proceeds - usdt_amount) / usdt_amount)
            return {
                "action":        "sell",
                "success":       True,
                "btc_amount":    filled,
                "usdt_received": proceeds,
                "avg_price":     avg_p,
                "order_id":      order.get("id"),
            }
        return {"action": "sell", "success": False, "reason": "Order failed"}

    # ─────────────────────────────────────────────────────────────────────────
    # State sync
    # ─────────────────────────────────────────────────────────────────────────

    def _sync_state(self) -> None:
        """Синхронізує внутрішній стан з біржею."""
        try:
            balance  = self.exchange.get_balance()
            position = balance["position_pct"]
            pv       = balance["total_usdt"]
            trade_log.balance(pv, balance["USDT_free"], balance["BTC_total"] * balance["btc_price"])
            log.info(f"State synced | Position: {position:.1%} | Value: ${pv:.2f}")
        except Exception as e:
            log.warning(f"State sync failed: {e}")

    def emergency_close(self) -> dict:
        """
        Аварійне закриття всіх позицій.
        Викликається автоматично при спрацюванні hard risk limits.
        """
        log.warning("🚨 АВАРІЙНЕ ЗАКРИТТЯ ПОЗИЦІЙ!")
        result = self.exchange.close_position()
        self.exchange.cancel_all_orders()
        return result or {"action": "emergency_close", "success": True}

    # ─────────────────────────────────────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        """Повертає поточний стан позиції та ризику."""
        try:
            balance = self.exchange.get_balance()
            return {
                **balance,
                **self.risk.get_status(),
            }
        except Exception as e:
            return {"error": str(e)}