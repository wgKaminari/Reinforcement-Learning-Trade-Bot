"""
scripts/live.py
---------------
🔴 LIVE TRADING — реальні гроші.
Запускає бота в production режимі.

ВАЖЛИВО перед запуском:
    1. python scripts/backtest.py → переконатись що модель прибуткова
    2. python scripts/live.py --paper → протестуй 2 тижні в paper mode
    3. Заповни config/secrets.yaml з реальними API ключами
    4. Встанови початковий капітал у config/config.yaml

Usage:
    python scripts/live.py --paper               # Paper trading (без грошей)
    python scripts/live.py --model models/final  # Live з фінальною моделлю
    python scripts/live.py --dry-run             # Один крок без виконання
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from agents.sac_agent import SACAgent, SACConfig
from config.settings import cfg, get_device, validate_secrets
from data.downloader import update_data
from data.features import FeatureEngineer
from data.state_builder import StateBuilder, PortfolioState
from utils.logger import get_logger, setup_logger

setup_logger(log_dir="logs", level="INFO")
log = get_logger(__name__)

# ── Graceful shutdown ──────────────────────────────────────────────────────────

_running = True

def _signal_handler(signum, frame):
    global _running
    log.warning("⚠️  Отримано сигнал зупинки — завершуємо поточний крок...")
    _running = False

signal.signal(signal.SIGINT,  _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ── Paper trading balance tracker ─────────────────────────────────────────────

class PaperPortfolio:
    """Симулює баланс для paper trading."""

    def __init__(self, initial_balance: float = 1000.0):
        self.initial   = initial_balance
        self.usdt      = initial_balance
        self.btc       = 0.0
        self.position  = 0.0

    def update(self, target_position: float, price: float,
               commission_rate: float = 0.001) -> dict:
        total = self.usdt + self.btc * price
        delta = target_position - self.position

        if abs(delta) > 0.02:
            trade_value = abs(delta) * total
            commission  = trade_value * commission_rate

            if delta > 0:
                spend    = min(trade_value + commission, self.usdt)
                self.btc  += (spend - commission) / price
                self.usdt -= spend
            else:
                sell_btc  = min(trade_value / price, self.btc)
                proceeds  = sell_btc * price - commission
                self.usdt += proceeds
                self.btc  -= sell_btc

            self.usdt     = max(0.0, self.usdt)
            self.btc      = max(0.0, self.btc)
            total_new     = self.usdt + self.btc * price
            self.position = (self.btc * price / total_new) if total_new > 0 else 0.0

        total = self.usdt + self.btc * price
        return {
            "total_usdt": total,
            "usdt_free":  self.usdt,
            "btc_held":   self.btc,
            "position":   self.position,
            "return_pct": (total / self.initial - 1) * 100,
        }


# ── Live Bot ──────────────────────────────────────────────────────────────────

class LiveBot:
    """
    Основний production бот.
    Запускається на 1h свічках — діє при кожному закритті свічки.
    """

    def __init__(
        self,
        model_dir:   str,
        model_tag:   str = "best",
        paper:       bool = True,
        dry_run:     bool = False,
    ):
        self.paper   = paper
        self.dry_run = dry_run
        self.device  = get_device()

        # ── Data & Features ──────────────────────────────────
        self.fe       = FeatureEngineer()
        self.sb       = StateBuilder()
        self._df_hist = None   # завантажується при старті

        # ── Portfolio (paper або live) ────────────────────────
        self.paper_portfolio = PaperPortfolio(cfg.trading.initial_capital)
        self.order_manager   = None   # ініціалізується якщо не paper

        # ── Risk tracking ─────────────────────────────────────
        self._peak_value = cfg.trading.initial_capital
        self._steps_in_pos = 0

        # ── Agent ─────────────────────────────────────────────
        log.info(f"Завантаження моделі: {model_dir}/sac_{model_tag}.pt")
        self.agent = self._load_agent(model_dir, model_tag)

        mode = "PAPER" if paper else "🔴 LIVE"
        log.info(f"LiveBot готовий | Режим: {mode} | Device: {self.device}")

    def _load_agent(self, model_dir: str, tag: str) -> SACAgent:
        """Завантажує trained agent."""
        # Спочатку завантажимо дані щоб дізнатись obs_shape
        df_raw  = update_data(cfg.trading.symbol, cfg.trading.timeframe)
        df_feat = self.fe.compute_all(df_raw)
        df_norm = self.fe.normalize(df_feat)
        self._df_hist = df_norm

        obs_shape = self.sb.get_observation_shape(df_norm)
        agent = SACAgent(
            obs_shape=obs_shape,
            device=self.device,
            sac_cfg=SACConfig(buffer_size=1000, learning_starts=500),
        )
        agent.load_actor_only(Path(model_dir), tag=tag)
        return agent

    # ─────────────────────────────────────────────────────────────────────────
    # Main loop
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Запускає нескінченний торговий цикл."""
        log.info("=" * 60)
        log.info(f"  🤖  RL Trade Bot — {'PAPER' if self.paper else '🔴 LIVE'} Trading")
        log.info(f"  Symbol: {cfg.trading.symbol} | Timeframe: {cfg.trading.timeframe}")
        log.info("=" * 60)

        global _running
        step = 0

        while _running:
            step_start = time.time()

            try:
                self._trading_step(step)
            except Exception as e:
                log.error(f"Помилка на кроці {step}: {e}")
                import traceback
                traceback.print_exc()

            step += 1

            if self.dry_run:
                log.info("Dry-run завершено (один крок)")
                break

            # Чекаємо до наступного закриття 1h свічки
            wait_sec = self._seconds_to_next_candle()
            if _running and wait_sec > 0:
                log.info(f"⏳ Наступна свічка через {wait_sec/60:.1f} хв...")
                time.sleep(wait_sec)

        log.info("🛑 Бот зупинено")
        if not self.paper and self.order_manager:
            log.info("Закриваємо всі позиції...")
            self.order_manager.emergency_close()

    def _trading_step(self, step: int) -> None:
        """Один торговий крок при закритті свічки."""

        # ── 1. Оновлюємо дані ─────────────────────────────────
        log.info(f"\n{'─'*50}")
        log.info(f"Step {step} | {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        df_raw   = update_data(cfg.trading.symbol, cfg.trading.timeframe)
        df_feat  = self.fe.compute_all(df_raw)
        df_norm  = self.fe.normalize(df_feat)
        self._df_hist = df_norm

        current_price = float(df_norm["close"].iloc[-1])
        log.info(f"Price: ${current_price:,.2f}")

        # ── 2. Отримуємо portfolio стан ───────────────────────
        if self.paper:
            bal      = self.paper_portfolio.update(
                self.paper_portfolio.position, current_price, commission_rate=0
            )
            position = bal["position"]
            pv       = bal["total_usdt"]
        else:
            bal      = self.order_manager.get_status()
            position = bal.get("position_pct", 0.0)
            pv       = bal.get("total_usdt", cfg.trading.initial_capital)

        self._peak_value = max(self._peak_value, pv)
        drawdown = (self._peak_value - pv) / self._peak_value

        # ── 3. Будуємо observation ────────────────────────────
        portfolio = PortfolioState(
            position=position,
            unrealized_pnl=(pv / cfg.trading.initial_capital) - 1.0,
            balance_ratio=pv / cfg.trading.initial_capital,
            drawdown=drawdown,
            time_in_trade=min(1.0, self._steps_in_pos / 100),
        )

        idx = len(df_norm) - 1   # останній рядок
        obs = self.sb.build(df_norm, idx=idx, portfolio=portfolio)

        # ── 4. Дія агента ─────────────────────────────────────
        action = self.agent.select_action(obs, deterministic=True)
        target_position = float(np.clip(action[0], 0.0, 1.0))

        log.info(
            f"Agent action: {target_position:.3f} | "
            f"Current position: {position:.3f} | "
            f"Delta: {target_position - position:+.3f}"
        )

        # ── 5. Виконуємо ──────────────────────────────────────
        if self.dry_run:
            log.info(f"[DRY RUN] Не виконуємо ордер")
            return

        if self.paper:
            result = self.paper_portfolio.update(target_position, current_price)
            ret_pct = result["return_pct"]
            log.info(
                f"📊 PAPER | Value: ${result['total_usdt']:.2f} | "
                f"Return: {ret_pct:+.2f}% | "
                f"Position: {result['position']:.1%}"
            )
        else:
            result = self.order_manager.execute(target_position)
            log.info(f"Live result: {result}")

        # ── 6. Steps in position ──────────────────────────────
        self._steps_in_pos = (self._steps_in_pos + 1) if target_position > 0.01 else 0

    # ─────────────────────────────────────────────────────────────────────────
    # Timing
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _seconds_to_next_candle(timeframe: str = "1h") -> float:
        """Повертає секунди до закриття наступної свічки."""
        now = datetime.now()

        if timeframe == "1h":
            # Наступна свічка — початок наступної години
            next_hour = now.replace(minute=0, second=0, microsecond=0)
            from datetime import timedelta
            next_hour += timedelta(hours=1)
            wait = (next_hour - now).total_seconds()
            # Додаємо 5 секунд щоб свічка точно закрилась
            return max(0, wait + 5)

        return 60.0   # default 1 хвилина


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Run RL Trade Bot")
    p.add_argument("--model",   type=str, default="models/final",
                   help="Директорія з моделлю")
    p.add_argument("--tag",     type=str, default="latest",
                   help="Тег моделі: best | latest")
    p.add_argument("--paper",   action="store_true", default=True,
                   help="Paper trading (default: True)")
    p.add_argument("--live",    action="store_true",
                   help="🔴 LIVE trading (реальні гроші!)")
    p.add_argument("--dry-run", action="store_true",
                   help="Один крок, без виконання ордерів")
    return p.parse_args()


def main():
    args  = parse_args()
    paper = not args.live

    if not paper:
        print("\n" + "🔴 " * 20)
        print("  УВАГА! Ти запускаєш LIVE TRADING з РЕАЛЬНИМИ ГРОШИМА!")
        print("  Переконайся що:")
        print("  1. Backtest показав стабільний Sharpe > 1.5")
        print("  2. Paper trading пройшло успішно (2+ тижні)")
        print("  3. Ти готовий втратити частину капіталу")
        print("🔴 " * 20 + "\n")
        confirm = input("Введи 'YES' для підтвердження: ")
        if confirm != "YES":
            print("Скасовано.")
            return
        validate_secrets()

    bot = LiveBot(
        model_dir=args.model,
        model_tag=args.tag,
        paper=paper,
        dry_run=args.dry_run,
    )
    bot.run()


if __name__ == "__main__":
    main()