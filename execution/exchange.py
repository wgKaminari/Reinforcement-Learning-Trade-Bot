"""
execution/exchange.py
---------------------
CCXT wrapper для Binance Spot.
Абстрагує всі виклики до біржі за чистим інтерфейсом.

Usage:
    from execution.exchange import BinanceExchange
    ex = BinanceExchange()
    price  = ex.get_price("BTC/USDT")
    order  = ex.place_market_order("BTC/USDT", "buy", 0.001)
    balance = ex.get_balance()
"""

from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path
from typing import Literal

import ccxt

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg, secrets
from utils.logger import get_logger

log = get_logger(__name__)

OrderSide = Literal["buy", "sell"]


class BinanceExchange:
    """
    Тонка обгортка над ccxt.binance для Spot торгівлі.

    Особливості:
        - Автоматичний retry при network errors (3 спроби)
        - Rate limit дотримання (вбудований у ccxt)
        - Precision handling (Binance вимагає точну кількість decimal)
        - Testnet підтримка (безпечне тестування)
    """

    MAX_RETRIES = 3
    RETRY_DELAY = 2.0   # секунди між спробами

    def __init__(self, testnet: bool = False):
        self.symbol   = cfg.trading.symbol
        self.testnet  = testnet

        api_key    = secrets.get_nested("binance", "api_key")
        api_secret = secrets.get_nested("binance", "api_secret")

        if testnet:
            api_key    = secrets.get_nested("binance", "testnet_api_key",    default="")
            api_secret = secrets.get_nested("binance", "testnet_api_secret", default="")

        self._exchange = ccxt.binance({
            "apiKey":           api_key,
            "secret":           api_secret,
            "enableRateLimit":  True,
            "options": {
                "defaultType":   "spot",
                "adjustForTimeDifference": True,
            },
        })

        if testnet:
            self._exchange.set_sandbox_mode(True)
            log.warning("⚠️  TESTNET режим увімкнено")

        # Кешуємо market info
        self._markets: dict = {}
        self._load_markets()

        log.info(
            f"BinanceExchange | symbol: {self.symbol} | "
            f"testnet: {testnet}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Market data
    # ─────────────────────────────────────────────────────────────────────────

    def get_price(self, symbol: str | None = None) -> float:
        """Повертає поточну ринкову ціну (last trade price)."""
        sym    = symbol or self.symbol
        ticker = self._call("fetch_ticker", sym)
        return float(ticker["last"])

    def get_orderbook(self, symbol: str | None = None, limit: int = 10) -> dict:
        """Повертає order book (bid/ask)."""
        sym = symbol or self.symbol
        ob  = self._call("fetch_order_book", sym, limit)
        return {
            "bids":   ob["bids"][:limit],
            "asks":   ob["asks"][:limit],
            "spread": ob["asks"][0][0] - ob["bids"][0][0] if ob["bids"] and ob["asks"] else None,
        }

    def get_ohlcv(
        self,
        symbol:    str | None = None,
        timeframe: str = "1h",
        limit:     int = 100,
    ) -> list:
        """Повертає останні OHLCV свічки."""
        sym = symbol or self.symbol
        return self._call("fetch_ohlcv", sym, timeframe, None, limit)

    def get_24h_stats(self, symbol: str | None = None) -> dict:
        """Повертає 24h статистику (volume, change, high, low)."""
        sym    = symbol or self.symbol
        ticker = self._call("fetch_ticker", sym)
        return {
            "price":         float(ticker["last"]),
            "change_24h":    float(ticker.get("percentage", 0)),
            "volume_24h":    float(ticker.get("quoteVolume", 0)),
            "high_24h":      float(ticker.get("high", 0)),
            "low_24h":       float(ticker.get("low", 0)),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Account
    # ─────────────────────────────────────────────────────────────────────────

    def get_balance(self) -> dict[str, float]:
        """
        Повертає баланс рахунку.

        Returns:
            {"BTC": 0.001, "USDT": 500.0, "total_usdt": 565.0}
        """
        balance = self._call("fetch_balance")
        price   = self.get_price()

        btc_free   = float(balance.get("BTC",  {}).get("free",  0))
        usdt_free  = float(balance.get("USDT", {}).get("free",  0))
        btc_total  = float(balance.get("BTC",  {}).get("total", 0))
        usdt_total = float(balance.get("USDT", {}).get("total", 0))

        return {
            "BTC_free":    btc_free,
            "BTC_total":   btc_total,
            "USDT_free":   usdt_free,
            "USDT_total":  usdt_total,
            "total_usdt":  usdt_total + btc_total * price,
            "btc_price":   price,
            "position_pct": (btc_total * price) / max(usdt_total + btc_total * price, 1),
        }

    def get_open_orders(self, symbol: str | None = None) -> list:
        """Повертає список відкритих ордерів."""
        sym = symbol or self.symbol
        return self._call("fetch_open_orders", sym)

    def get_order(self, order_id: str, symbol: str | None = None) -> dict:
        """Повертає статус ордеру по ID."""
        sym = symbol or self.symbol
        return self._call("fetch_order", order_id, sym)

    # ─────────────────────────────────────────────────────────────────────────
    # Order execution
    # ─────────────────────────────────────────────────────────────────────────

    def place_market_order(
        self,
        side:   OrderSide,
        amount: float,
        symbol: str | None = None,
    ) -> dict | None:
        """
        Розміщує ринковий ордер.

        Args:
            side:   "buy" | "sell"
            amount: Кількість BTC (не USDT!)
            symbol: Торгова пара

        Returns:
            Деталі виконаного ордеру або None при помилці
        """
        sym = symbol or self.symbol

        # Застосовуємо precision
        amount = self._apply_amount_precision(sym, amount)
        if amount <= 0:
            log.warning(f"Ордер скасований: amount={amount} занадто малий")
            return None

        log.info(f"📤 Market order: {side.upper()} {amount:.6f} BTC @ MARKET")
        order = self._call("create_market_order", sym, side, amount)

        if order:
            filled_price = float(order.get("price") or order.get("average") or 0)
            filled_amt   = float(order.get("filled", amount))
            log.info(
                f"✅ Ордер виконано | "
                f"Side: {side} | Amount: {filled_amt:.6f} | "
                f"Price: {filled_price:.2f} | ID: {order.get('id', '?')}"
            )
        return order

    def place_limit_order(
        self,
        side:   OrderSide,
        amount: float,
        price:  float,
        symbol: str | None = None,
    ) -> dict | None:
        """
        Розміщує лімітний ордер.

        Args:
            side:   "buy" | "sell"
            amount: Кількість BTC
            price:  Ціна USDT
            symbol: Торгова пара
        """
        sym    = symbol or self.symbol
        amount = self._apply_amount_precision(sym, amount)
        price  = self._apply_price_precision(sym, price)

        if amount <= 0:
            return None

        log.info(f"📤 Limit order: {side.upper()} {amount:.6f} BTC @ {price:.2f}")
        return self._call("create_limit_order", sym, side, amount, price)

    def cancel_order(self, order_id: str, symbol: str | None = None) -> dict | None:
        """Скасовує ордер по ID."""
        sym = symbol or self.symbol
        log.info(f"❌ Скасування ордеру: {order_id}")
        return self._call("cancel_order", order_id, sym)

    def cancel_all_orders(self, symbol: str | None = None) -> list:
        """Скасовує всі відкриті ордери."""
        sym    = symbol or self.symbol
        orders = self.get_open_orders(sym)
        cancelled = []
        for o in orders:
            result = self.cancel_order(o["id"], sym)
            if result:
                cancelled.append(result)
        log.info(f"Скасовано {len(cancelled)} ордерів")
        return cancelled

    def close_position(self, symbol: str | None = None) -> dict | None:
        """Продає всі BTC (повне закриття позиції)."""
        sym     = symbol or self.symbol
        balance = self.get_balance()
        btc_qty = balance["BTC_free"]

        if btc_qty < 0.00001:
            log.info("Позиція вже закрита")
            return None

        log.info(f"🔒 Закриття позиції: {btc_qty:.6f} BTC")
        return self.place_market_order("sell", btc_qty, sym)

    # ─────────────────────────────────────────────────────────────────────────
    # Precision helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _apply_amount_precision(self, symbol: str, amount: float) -> float:
        """Округлює amount до precision що вимагає Binance."""
        try:
            return float(self._exchange.amount_to_precision(symbol, amount))
        except Exception:
            return round(amount, 6)

    def _apply_price_precision(self, symbol: str, price: float) -> float:
        """Округлює price до precision що вимагає Binance."""
        try:
            return float(self._exchange.price_to_precision(symbol, price))
        except Exception:
            return round(price, 2)

    def _load_markets(self) -> None:
        """Завантажує market info (один раз при старті)."""
        try:
            self._markets = self._exchange.load_markets()
            log.debug(f"Markets завантажені: {len(self._markets)} пар")
        except Exception as e:
            log.warning(f"Не вдалось завантажити markets: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # Retry wrapper
    # ─────────────────────────────────────────────────────────────────────────

    def _call(self, method: str, *args, **kwargs):
        """
        Викликає CCXT метод з автоматичним retry.
        Обробляє: NetworkError, RateLimitExceeded, ExchangeNotAvailable.
        """
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                return getattr(self._exchange, method)(*args, **kwargs)

            except ccxt.RateLimitExceeded:
                wait = self.RETRY_DELAY * attempt * 2
                log.warning(f"Rate limit! Чекаємо {wait:.0f}s (attempt {attempt})")
                time.sleep(wait)

            except ccxt.NetworkError as e:
                log.warning(f"Network error ({attempt}/{self.MAX_RETRIES}): {e}")
                if attempt < self.MAX_RETRIES:
                    time.sleep(self.RETRY_DELAY * attempt)
                else:
                    log.error(f"Network error після {self.MAX_RETRIES} спроб: {e}")
                    return None

            except ccxt.ExchangeNotAvailable as e:
                log.warning(f"Exchange недоступна ({attempt}): {e}")
                time.sleep(self.RETRY_DELAY * attempt * 3)

            except ccxt.InsufficientFunds as e:
                log.error(f"Недостатньо коштів: {e}")
                return None

            except ccxt.InvalidOrder as e:
                log.error(f"Невалідний ордер: {e}")
                return None

            except ccxt.ExchangeError as e:
                log.error(f"Exchange error: {e}")
                return None

        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Properties
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        """Перевіряє з'єднання з біржею."""
        try:
            self._exchange.fetch_time()
            return True
        except Exception:
            return False


# ── Quick test (Read-Only, без API ключів) ────────────────────────────────────

if __name__ == "__main__":
    print("=== Exchange Test (Read-Only) ===\n")

    # Для тесту — без API ключів (тільки публічні endpoints)
    ex = ccxt.binance({"enableRateLimit": True})
    ex.load_markets()

    # Ціна
    ticker = ex.fetch_ticker("BTC/USDT")
    print(f"BTC/USDT Price:  ${ticker['last']:,.2f}")
    print(f"24h Change:      {ticker.get('percentage', 0):+.2f}%")
    print(f"24h Volume:      ${ticker.get('quoteVolume', 0):,.0f}")

    # Order book
    ob = ex.fetch_order_book("BTC/USDT", limit=3)
    best_bid = ob['bids'][0][0]
    best_ask = ob['asks'][0][0]
    spread   = best_ask - best_bid
    print(f"\nOrder Book:")
    print(f"  Best Bid: ${best_bid:,.2f}")
    print(f"  Best Ask: ${best_ask:,.2f}")
    print(f"  Spread:   ${spread:.2f} ({spread/best_bid*100:.4f}%)")

    print("\n✅ Exchange connection OK!")
    print("⚠️  Для live trading потрібно заповнити config/secrets.yaml")