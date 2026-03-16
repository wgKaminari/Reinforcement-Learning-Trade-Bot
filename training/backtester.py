"""
training/backtester.py
----------------------
Backtesting engine — реалістична симуляція торгівлі на historical даних.
Обчислює повний набір торгових метрик та порівнює з baseline.

Usage:
    from training.backtester import Backtester
    bt = Backtester(agent, df_test)
    results = bt.run()
    bt.print_report(results)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

import sys
sys.path.append(str(Path(__file__).parent.parent))

from agents.sac_agent import SACAgent
from config.settings import cfg
from data.features import FeatureEngineer
from data.state_builder import StateBuilder, PortfolioState
from utils.logger import get_logger

log = get_logger(__name__)


# ── Trade record ──────────────────────────────────────────────────────────────

class Trade(NamedTuple):
    timestamp:      pd.Timestamp
    action:         str            # 'buy' | 'sell'
    position_before: float
    position_after:  float
    price:           float
    portfolio_value: float
    commission:      float


# ── Results ───────────────────────────────────────────────────────────────────

@dataclass
class BacktestResults:
    """Повний результат backtesting."""

    # Equity curve
    timestamps:       list[pd.Timestamp] = field(default_factory=list)
    portfolio_values: list[float]        = field(default_factory=list)
    positions:        list[float]        = field(default_factory=list)
    prices:           list[float]        = field(default_factory=list)

    # Trades
    trades: list[Trade] = field(default_factory=list)

    # ── Метрики (заповнюються в calculate_metrics) ────────────
    total_return:       float = 0.0
    annualized_return:  float = 0.0
    sharpe_ratio:       float = 0.0
    sortino_ratio:      float = 0.0
    calmar_ratio:       float = 0.0
    max_drawdown:       float = 0.0
    max_drawdown_days:  int   = 0
    win_rate:           float = 0.0
    profit_factor:      float = 0.0
    avg_trade_return:   float = 0.0
    n_trades:           int   = 0
    total_commission:   float = 0.0
    avg_holding_hours:  float = 0.0

    # Baseline comparisons
    buy_hold_return:    float = 0.0
    buy_hold_sharpe:    float = 0.0

    # Config
    initial_balance:    float = 1000.0
    final_balance:      float = 1000.0
    start_date:         str   = ""
    end_date:           str   = ""
    n_days:             int   = 0


# ── Backtester ────────────────────────────────────────────────────────────────

class Backtester:
    """
    Tick-by-tick backtesting engine.

    Особливості:
        - Реалістичні комісії та slippage
        - Funding rate (якщо Futures)
        - Порівняння з Buy & Hold baseline
        - Повний набір risk-adjusted метрик
    """

    def __init__(
        self,
        agent:           SACAgent,
        df:              pd.DataFrame,
        initial_balance: float = 1000.0,
        commission_rate: float = 0.001,
        slippage:        float = 0.0005,
    ):
        self.agent           = agent
        self.df              = df
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.slippage        = slippage
        self.state_builder   = StateBuilder()

    def run(self, start_idx: int | None = None) -> BacktestResults:
        """
        Запускає повний backtest на df.

        Args:
            start_idx: Початковий індекс (None = lookback_window)

        Returns:
            BacktestResults з equity curve та метриками
        """
        lookback = cfg.data.lookback_window
        start    = start_idx or lookback
        n_steps  = len(self.df) - start

        log.info(
            f"Backtest: {n_steps:,} steps | "
            f"{self.df.index[start].date()} → {self.df.index[-1].date()}"
        )

        results = BacktestResults(
            initial_balance=self.initial_balance,
            start_date=str(self.df.index[start].date()),
            end_date=str(self.df.index[-1].date()),
        )

        # ── Portfolio state ───────────────────────────────────
        balance_usdt = self.initial_balance
        btc_held     = 0.0
        position     = 0.0
        peak_value   = self.initial_balance
        steps_in_pos = 0

        self.agent.set_training_mode(False)

        for idx in range(start, len(self.df)):
            price = float(self.df["close"].iloc[idx])
            portfolio_value = balance_usdt + btc_held * price
            peak_value = max(peak_value, portfolio_value)

            # ── Будуємо observation ───────────────────────────
            portfolio = PortfolioState(
                position=position,
                unrealized_pnl=(portfolio_value / self.initial_balance) - 1.0,
                balance_ratio=portfolio_value / self.initial_balance,
                drawdown=(peak_value - portfolio_value) / (peak_value + 1e-10),
                time_in_trade=min(1.0, steps_in_pos / 100),
            )
            obs = self.state_builder.build(self.df, idx=idx, portfolio=portfolio)

            # ── Отримуємо дію від агента ──────────────────────
            action = self.agent.select_action(obs, deterministic=True)
            target_position = float(np.clip(action[0], 0.0, 1.0))

            # ── Виконуємо торгівлю ────────────────────────────
            delta = target_position - position
            commission = 0.0

            if abs(delta) > 0.01:   # мінімальний поріг
                trade_value = abs(delta) * portfolio_value
                commission  = trade_value * self.commission_rate

                if delta > 0:   # buy BTC
                    eff_price       = price * (1 + self.slippage)
                    usdt_to_spend   = min(trade_value + commission, balance_usdt)
                    btc_to_buy      = (usdt_to_spend - commission) / eff_price
                    balance_usdt   -= usdt_to_spend
                    btc_held       += btc_to_buy
                else:           # sell BTC
                    eff_price       = price * (1 - self.slippage)
                    btc_to_sell     = min(trade_value / price, btc_held)
                    usdt_received   = btc_to_sell * eff_price - commission
                    balance_usdt   += usdt_received
                    btc_held       -= btc_to_sell

                balance_usdt = max(0.0, balance_usdt)
                btc_held     = max(0.0, btc_held)

                # Оновлюємо position ratio
                new_val  = balance_usdt + btc_held * price
                position = np.clip(btc_held * price / (new_val + 1e-10), 0.0, 1.0)

                results.trades.append(Trade(
                    timestamp=self.df.index[idx],
                    action="buy" if delta > 0 else "sell",
                    position_before=position - delta,
                    position_after=position,
                    price=price,
                    portfolio_value=new_val,
                    commission=commission,
                ))

            # ── Оновлюємо steps in position ───────────────────
            steps_in_pos = (steps_in_pos + 1) if position > 0.01 else 0

            # ── Записуємо equity curve ────────────────────────
            pv = balance_usdt + btc_held * price
            results.timestamps.append(self.df.index[idx])
            results.portfolio_values.append(pv)
            results.positions.append(position)
            results.prices.append(price)

        results.final_balance = results.portfolio_values[-1]
        results.n_days        = (self.df.index[-1] - self.df.index[start]).days

        self._calculate_metrics(results)
        self._calculate_baseline(results)

        log.info(
            f"Backtest завершено | "
            f"Return: {results.total_return:+.2%} | "
            f"Sharpe: {results.sharpe_ratio:.3f} | "
            f"MaxDD: {results.max_drawdown:.2%}"
        )
        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Metrics
    # ─────────────────────────────────────────────────────────────────────────

    def _calculate_metrics(self, r: BacktestResults) -> None:
        """Обчислює всі торгові метрики."""
        pv   = np.array(r.portfolio_values)
        rets = np.diff(pv) / pv[:-1]   # step returns
        n    = len(rets)

        # ── Returns ───────────────────────────────────────────
        r.total_return      = (r.final_balance / r.initial_balance) - 1.0
        steps_per_year      = 8760   # 1h candles
        r.annualized_return = (1 + r.total_return) ** (steps_per_year / max(n, 1)) - 1

        # ── Sharpe ratio (annualized) ─────────────────────────
        if n > 0 and rets.std() > 0:
            r.sharpe_ratio = float(
                rets.mean() / rets.std() * np.sqrt(steps_per_year)
            )

        # ── Sortino ratio (downside deviation) ───────────────
        downside = rets[rets < 0]
        if len(downside) > 0 and downside.std() > 0:
            r.sortino_ratio = float(
                rets.mean() / downside.std() * np.sqrt(steps_per_year)
            )

        # ── Max Drawdown ──────────────────────────────────────
        peak     = np.maximum.accumulate(pv)
        drawdown = (peak - pv) / (peak + 1e-10)
        r.max_drawdown = float(drawdown.max())

        # Тривалість max drawdown
        dd_start = np.argmax(drawdown)
        if dd_start > 0:
            r.max_drawdown_days = int(
                (r.timestamps[dd_start] - r.timestamps[0]).total_seconds() / 86400
            )

        # ── Calmar ratio ──────────────────────────────────────
        if r.max_drawdown > 0:
            r.calmar_ratio = float(r.annualized_return / r.max_drawdown)

        # ── Trade stats ───────────────────────────────────────
        r.n_trades        = len(r.trades)
        r.total_commission = sum(t.commission for t in r.trades)

        if r.trades:
            # Виявляємо round trips (buy → sell)
            trade_returns = self._calc_trade_returns(r.trades, pv, r.timestamps)
            if trade_returns:
                wins  = [x for x in trade_returns if x > 0]
                loses = [x for x in trade_returns if x < 0]
                r.win_rate        = len(wins) / len(trade_returns)
                r.avg_trade_return = float(np.mean(trade_returns))
                total_profit = sum(wins)
                total_loss   = abs(sum(loses))
                r.profit_factor = total_profit / total_loss if total_loss > 0 else np.inf

    def _calculate_baseline(self, r: BacktestResults) -> None:
        """Розраховує Buy & Hold baseline."""
        prices = np.array(r.prices)
        if len(prices) < 2:
            return

        bh_return = (prices[-1] / prices[0]) - 1.0
        r.buy_hold_return = float(bh_return)

        bh_rets = np.diff(prices) / prices[:-1]
        if bh_rets.std() > 0:
            r.buy_hold_sharpe = float(
                bh_rets.mean() / bh_rets.std() * np.sqrt(8760)
            )

    def _calc_trade_returns(
        self,
        trades: list[Trade],
        pv: np.ndarray,
        timestamps: list[pd.Timestamp],
    ) -> list[float]:
        """Визначає return кожної round-trip торгівлі (buy → sell)."""
        returns = []
        entry_value = None

        for trade in trades:
            if trade.action == "buy" and entry_value is None:
                entry_value = trade.portfolio_value
            elif trade.action == "sell" and entry_value is not None:
                ret = (trade.portfolio_value / entry_value) - 1.0
                returns.append(ret)
                entry_value = None

        return returns

    # ─────────────────────────────────────────────────────────────────────────
    # Reporting
    # ─────────────────────────────────────────────────────────────────────────

    def print_report(self, r: BacktestResults) -> None:
        """Виводить красивий звіт у консоль."""
        sep = "─" * 55

        print(f"\n{'═'*55}")
        print(f"  📊  BACKTEST REPORT")
        print(f"{'═'*55}")
        print(f"  Period:        {r.start_date} → {r.end_date} ({r.n_days} days)")
        print(f"  Balance:       ${r.initial_balance:,.2f} → ${r.final_balance:,.2f}")
        print(sep)

        # Returns
        emoji_ret = "🟢" if r.total_return > 0 else "🔴"
        print(f"  {emoji_ret} Total Return:     {r.total_return:>+10.2%}")
        print(f"  📈 Annual Return:   {r.annualized_return:>+10.2%}")
        print(f"  💹 Buy & Hold:      {r.buy_hold_return:>+10.2%}")
        print(sep)

        # Risk metrics
        print(f"  ⚡ Sharpe Ratio:    {r.sharpe_ratio:>10.3f}  (B&H: {r.buy_hold_sharpe:.3f})")
        print(f"  📉 Sortino Ratio:   {r.sortino_ratio:>10.3f}")
        print(f"  🏔️  Calmar Ratio:    {r.calmar_ratio:>10.3f}")
        print(f"  ⬇️  Max Drawdown:    {r.max_drawdown:>10.2%}")
        print(sep)

        # Trade stats
        print(f"  🔁 Trades:          {r.n_trades:>10,}")
        print(f"  🎯 Win Rate:        {r.win_rate:>10.1%}")
        print(f"  💰 Profit Factor:   {r.profit_factor:>10.3f}")
        print(f"  📊 Avg Trade Ret:   {r.avg_trade_return:>+10.3%}")
        print(f"  💸 Commission:      ${r.total_commission:>9.2f}")
        print(f"{'═'*55}\n")

        # Verdict
        is_good = (
            r.sharpe_ratio > 1.0 and
            r.total_return > r.buy_hold_return and
            r.max_drawdown < 0.15
        )
        verdict = "✅ Стратегія ПЕРЕВЕРШУЄ Buy & Hold" if is_good else \
                  "⚠️  Стратегія потребує доопрацювання"
        print(f"  {verdict}\n")

    def to_dataframe(self, r: BacktestResults) -> pd.DataFrame:
        """Конвертує equity curve у DataFrame для аналізу/побудови графіку."""
        df = pd.DataFrame({
            "timestamp":       r.timestamps,
            "portfolio_value": r.portfolio_values,
            "position":        r.positions,
            "price":           r.prices,
        }).set_index("timestamp")

        df["returns"]  = df["portfolio_value"].pct_change()
        df["drawdown"] = 1 - df["portfolio_value"] / df["portfolio_value"].cummax()
        df["bh_value"] = r.initial_balance * (df["price"] / df["price"].iloc[0])
        return df


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Backtester Test (з random agent) ===\n")

    import torch
    from agents.sac_agent import SACAgent, SACConfig

    np.random.seed(42)
    n = 500
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    close = np.maximum(close, 1000)

    df_mock = pd.DataFrame({
        "open":   close + np.random.randn(n) * 50,
        "high":   close + np.abs(np.random.randn(n) * 100),
        "low":    close - np.abs(np.random.randn(n) * 100),
        "close":  close,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000),
    }, index=dates)

    from data.features import FeatureEngineer
    fe      = FeatureEngineer()
    df_feat = fe.compute_all(df_mock)
    df_norm = fe.normalize(df_feat)

    # Random agent для тесту
    obs_shape = (60, len([c for c in df_norm.columns
                          if c not in ["open","high","low","close","volume"]]) + 5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent  = SACAgent(obs_shape, device=device,
                      sac_cfg=SACConfig(buffer_size=100, learning_starts=50))

    bt = Backtester(agent, df_norm, initial_balance=1000.0)
    results = bt.run()
    bt.print_report(results)