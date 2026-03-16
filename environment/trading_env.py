"""
environment/trading_env.py
--------------------------
Custom Gymnasium Environment для BTC/USDT Spot Trading.

Observation space: Box(lookback × n_features)   float32
Action space:      Box(low=0, high=1, shape=(1,)) float32
    0.0 = повністю вийти в кеш
    1.0 = 100% капіталу в BTC

Usage:
    from environment.trading_env import TradingEnv
    env = TradingEnv(df_train)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg
from data.state_builder import StateBuilder, PortfolioState
from environment.reward import RewardCalculator
from utils.logger import get_logger

log = get_logger(__name__)


class TradingEnv(gym.Env):
    """
    Gymnasium environment для Spot BTC/USDT торгівлі.

    На кожному кроці:
        1. Отримуємо action від агента (target_position ∈ [0, 1])
        2. Виконуємо торгівлю (враховуємо комісії та slippage)
        3. Обчислюємо reward
        4. Будуємо новий observation
        5. Перевіряємо умови завершення

    Spot trading (на відміну від Futures):
        - action ∈ [0, 1]  (не [-1, 1], бо немає short)
        - 0.0 = все в USDT
        - 1.0 = все в BTC
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_balance:  float = 1000.0,
        commission_rate:  float = 0.001,
        slippage:         float = 0.0005,
        max_steps:        int | None = None,
        lookback:         int | None = None,
        reward_type:      str  = "combined",
        random_start:     bool = True,
        render_mode:      str | None = None,
    ):
        """
        Args:
            df:              DataFrame з features (вихід FeatureEngineer.compute_all)
            initial_balance: Початковий баланс у USDT
            commission_rate: Комісія Binance Spot (0.1%)
            slippage:        Модель slippage (0.05%)
            max_steps:       Максимальна кількість кроків в епізоді (None = весь df)
            lookback:        Кількість свічок в observation вікні
            reward_type:     Тип reward ("combined" | "log_return" | "sharpe")
            random_start:    True = випадковий початок епізоду в df
            render_mode:     "human" для виведення в консоль
        """
        super().__init__()

        self.df              = df
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.slippage        = slippage
        self.max_steps       = max_steps or cfg.environment.episode_length
        self.lookback        = lookback or cfg.data.lookback_window
        self.reward_type     = reward_type
        self.random_start    = random_start
        self.render_mode     = render_mode

        # ── Sub-modules ───────────────────────────────────────
        self.state_builder  = StateBuilder(lookback=self.lookback)
        self.reward_calc    = RewardCalculator(
            reward_type=reward_type,
            commission_rate=commission_rate,
            slippage=slippage,
        )

        # ── Observation & Action Spaces ───────────────────────
        obs_shape = self.state_builder.get_observation_shape(df)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs_shape,
            dtype=np.float32,
        )

        # Spot trading: [0, 1] = від 0% до 100% в BTC
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )

        # ── Internal state (ініціалізується в reset) ──────────
        self._current_step:    int   = 0
        self._start_step:      int   = 0
        self._position:        float = 0.0   # поточна частка в BTC [0, 1]
        self._balance_usdt:    float = initial_balance
        self._btc_held:        float = 0.0
        self._portfolio_value: float = initial_balance
        self._prev_value:      float = initial_balance
        self._peak_value:      float = initial_balance
        self._steps_in_trade:  int   = 0
        self._trade_history:   list  = []
        self._episode_rewards: list  = []

        log.info(
            f"TradingEnv | "
            f"obs_shape={obs_shape} | "
            f"steps={self.max_steps} | "
            f"balance={initial_balance:.0f} USDT"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ─────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Скидає environment на початок нового епізоду.

        Returns:
            (observation, info)
        """
        super().reset(seed=seed)

        # ── Обираємо початковий крок ──────────────────────────
        min_start = max(1, self.lookback)
        max_start = max(min_start, len(self.df) - self.max_steps - 1)

        if self.random_start and max_start > min_start:
            self._start_step = self.np_random.integers(min_start, max_start)
        else:
            self._start_step = min_start

        self._current_step = self._start_step

        # ── Скидаємо стан портфелю ────────────────────────────
        self._balance_usdt    = self.initial_balance
        self._btc_held        = 0.0
        self._position        = 0.0
        self._portfolio_value = self.initial_balance
        self._prev_value      = self.initial_balance
        self._peak_value      = self.initial_balance
        self._steps_in_trade  = 0
        self._trade_history   = []
        self._episode_rewards = []

        self.reward_calc.reset()

        obs  = self._get_observation()
        info = self._get_info()
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Виконує один крок у environment.

        Args:
            action: np.ndarray shape (1,), значення ∈ [0, 1]
                    — target position (% капіталу в BTC)

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        # ── 1. Парсинг action ─────────────────────────────────
        target_position = float(np.clip(action[0], 0.0, 1.0))
        prev_position   = self._position

        # ── 2. Отримуємо поточну ціну ─────────────────────────
        current_price = self._get_price()

        # ── 3. Виконуємо торгівлю ────────────────────────────
        self._execute_trade(target_position, current_price)

        # ── 4. Оновлюємо поточний крок ───────────────────────
        self._current_step += 1
        next_price = self._get_price()

        # ── 5. Оновлюємо вартість портфелю ───────────────────
        self._prev_value      = self._portfolio_value
        self._portfolio_value = self._calculate_portfolio_value(next_price)
        self._peak_value      = max(self._peak_value, self._portfolio_value)

        # ── 6. Обчислюємо reward ──────────────────────────────
        reward, reward_info = self.reward_calc.calculate(
            prev_portfolio_value=self._prev_value,
            curr_portfolio_value=self._portfolio_value,
            position_before=prev_position,
            position_after=self._position,
        )
        self._episode_rewards.append(reward)

        # ── 7. Оновлюємо steps in trade ──────────────────────
        if self._position > 0.01:
            self._steps_in_trade += 1
        else:
            self._steps_in_trade = 0

        # ── 8. Перевіряємо умови завершення ──────────────────
        terminated, truncated = self._check_done()

        # ── 9. Формуємо observation та info ──────────────────
        obs  = self._get_observation()
        info = {**self._get_info(), **reward_info}

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        """Виводить поточний стан в консоль."""
        step     = self._current_step - self._start_step
        ret_pct  = (self._portfolio_value / self.initial_balance - 1) * 100
        dd_pct   = (self._peak_value - self._portfolio_value) / self._peak_value * 100
        price    = self._get_price()

        print(
            f"Step {step:>4} | "
            f"Price: {price:>10.2f} | "
            f"Pos: {self._position:>5.1%} | "
            f"Value: {self._portfolio_value:>8.2f} | "
            f"Return: {ret_pct:>+7.2f}% | "
            f"DD: {dd_pct:>5.2f}%"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Trading mechanics
    # ─────────────────────────────────────────────────────────────────────────

    def _execute_trade(self, target_position: float, price: float) -> None:
        """
        Виконує реордер позиції з урахуванням комісій та slippage.

        Логіка:
            1. Обчислюємо delta (різниця між target та поточною позицією)
            2. Якщо delta мала (< 1%) — пропускаємо (уникаємо мікротрейдів)
            3. Інакше — виконуємо угоду з комісією + slippage
        """
        delta = target_position - self._position
        total_value = self._portfolio_value

        # Мінімальний поріг для торгівлі (уникаємо мікротрейдів)
        if abs(delta) < 0.01:
            return

        trade_value = abs(delta) * total_value

        # Slippage: купуємо дорожче, продаємо дешевше
        if delta > 0:   # buy
            effective_price = price * (1 + self.slippage)
        else:           # sell
            effective_price = price * (1 - self.slippage)

        commission = trade_value * self.commission_rate

        if delta > 0:
            # Купуємо BTC
            usdt_to_spend  = trade_value + commission
            usdt_to_spend  = min(usdt_to_spend, self._balance_usdt)   # не більше ніж є
            btc_to_buy     = (usdt_to_spend - commission) / effective_price
            self._balance_usdt -= usdt_to_spend
            self._btc_held     += btc_to_buy
        else:
            # Продаємо BTC
            btc_to_sell        = (trade_value / price)
            btc_to_sell        = min(btc_to_sell, self._btc_held)   # не більше ніж є
            usdt_received      = btc_to_sell * effective_price - commission
            self._balance_usdt += usdt_received
            self._btc_held     -= btc_to_sell

        # Захист від від'ємних значень (floating point)
        self._balance_usdt = max(0.0, self._balance_usdt)
        self._btc_held     = max(0.0, self._btc_held)

        # Оновлюємо position ratio
        total = self._calculate_portfolio_value(price)
        self._position = (self._btc_held * price / total) if total > 0 else 0.0
        self._position = np.clip(self._position, 0.0, 1.0)

        # Зберігаємо у trade history
        if abs(delta) > 0.01:
            self._trade_history.append({
                "step":     self._current_step,
                "action":   "buy" if delta > 0 else "sell",
                "delta":    delta,
                "price":    price,
                "commission": commission,
            })

    def _calculate_portfolio_value(self, price: float) -> float:
        """Обчислює загальну вартість портфелю (USDT + BTC × ціна)."""
        return self._balance_usdt + self._btc_held * price

    def _get_price(self) -> float:
        """Повертає close ціну поточного кроку."""
        idx = min(self._current_step, len(self.df) - 1)
        return float(self.df["close"].iloc[idx])

    # ─────────────────────────────────────────────────────────────────────────
    # Observation & Info
    # ─────────────────────────────────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """Будує observation tensor для поточного кроку."""
        portfolio = PortfolioState(
            position=self._position,
            unrealized_pnl=(self._portfolio_value / self.initial_balance) - 1.0,
            balance_ratio=self._portfolio_value / self.initial_balance,
            drawdown=(self._peak_value - self._portfolio_value) / (self._peak_value + 1e-10),
            time_in_trade=min(1.0, self._steps_in_trade / 100),
        )
        return self.state_builder.build(
            self.df,
            idx=self._current_step,
            portfolio=portfolio,
        )

    def _get_info(self) -> dict:
        """Повертає dict з метриками поточного кроку."""
        episode_steps  = self._current_step - self._start_step
        total_return   = (self._portfolio_value / self.initial_balance) - 1.0
        current_dd     = (self._peak_value - self._portfolio_value) / (self._peak_value + 1e-10)
        n_trades       = len(self._trade_history)
        episode_return = sum(self._episode_rewards)

        return {
            "step":              episode_steps,
            "portfolio_value":   self._portfolio_value,
            "balance_usdt":      self._balance_usdt,
            "btc_held":          self._btc_held,
            "position":          self._position,
            "total_return":      total_return,
            "current_drawdown":  current_dd,
            "peak_value":        self._peak_value,
            "n_trades":          n_trades,
            "episode_return":    episode_return,
            "sharpe":            self.reward_calc.recent_sharpe,
            "price":             self._get_price(),
        }

    def _check_done(self) -> tuple[bool, bool]:
        """
        Перевіряє умови завершення епізоду.

        terminated: Природне завершення (drawdown, банкрутство)
        truncated:  Досягнуто max_steps або кінець даних
        """
        episode_steps = self._current_step - self._start_step
        current_dd    = (self._peak_value - self._portfolio_value) / (self._peak_value + 1e-10)

        # Termination: ризик-контроль спрацював
        terminated = False
        if self._portfolio_value < self.initial_balance * 0.20:   # втрачено 80%
            log.debug(f"Terminated: bankruptcy at step {episode_steps}")
            terminated = True
        elif current_dd > cfg.risk.max_drawdown_pct:
            log.debug(f"Terminated: max drawdown {current_dd:.1%} at step {episode_steps}")
            terminated = True

        # Truncation: вичерпали кроки або дані
        truncated = False
        if episode_steps >= self.max_steps:
            truncated = True
        elif self._current_step >= len(self.df) - 1:
            truncated = True

        return terminated, truncated

    # ─────────────────────────────────────────────────────────────────────────
    # Episode summary
    # ─────────────────────────────────────────────────────────────────────────

    def get_episode_summary(self) -> dict:
        """
        Повертає підсумок завершеного епізоду.
        Корисно для логування під час тренування.
        """
        total_return = (self._portfolio_value / self.initial_balance) - 1.0
        n_trades     = len(self._trade_history)
        episode_steps = self._current_step - self._start_step

        buy_trades  = [t for t in self._trade_history if t["action"] == "buy"]
        sell_trades = [t for t in self._trade_history if t["action"] == "sell"]
        total_commission = sum(t["commission"] for t in self._trade_history)

        # Max drawdown за епізод
        if self._episode_rewards:
            cumsum  = np.cumsum(self._episode_rewards)
            running = np.maximum.accumulate(cumsum)
            max_dd  = float(np.max(running - cumsum))
        else:
            max_dd = 0.0

        return {
            "total_return":      total_return,
            "final_value":       self._portfolio_value,
            "peak_value":        self._peak_value,
            "episode_steps":     episode_steps,
            "n_trades":          n_trades,
            "n_buy_trades":      len(buy_trades),
            "n_sell_trades":     len(sell_trades),
            "total_commission":  total_commission,
            "max_drawdown":      max_dd,
            "sharpe":            self.reward_calc.recent_sharpe,
            "episode_reward":    sum(self._episode_rewards),
        }


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    print("=== TradingEnv Test ===\n")

    # Synthetic data
    np.random.seed(42)
    n = 1000
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 40000 + np.cumsum(np.random.randn(n) * 150)
    close = np.maximum(close, 1000)

    df_mock = pd.DataFrame({
        "open":  close + np.random.randn(n) * 50,
        "high":  close + np.abs(np.random.randn(n) * 80),
        "low":   close - np.abs(np.random.randn(n) * 80),
        "close": close,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000),
    }, index=dates)

    # Feature engineering
    from data.features import FeatureEngineer
    fe = FeatureEngineer()
    df_feat = fe.compute_all(df_mock)
    df_norm = fe.normalize(df_feat)

    # Створюємо environment
    env = TradingEnv(
        df=df_norm,
        initial_balance=1000.0,
        render_mode="human",
    )

    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space:      {env.action_space}")
    print(f"Початковий баланс: {env.initial_balance:.2f} USDT\n")

    # ── Gymnasium check ───────────────────────────────────────
    from gymnasium.utils.env_checker import check_env
    try:
        check_env(env, warn=True)
        print("✅ Gymnasium check PASSED\n")
    except Exception as e:
        print(f"⚠️  Gymnasium check warning: {e}\n")

    # ── Тестовий епізод ──────────────────────────────────────
    obs, info = env.reset(seed=42)
    print(f"Initial obs shape: {obs.shape}")
    print(f"Initial info: {info}\n")

    total_reward = 0.0
    for step in range(30):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    summary = env.get_episode_summary()
    print(f"\n=== Episode Summary ===")
    print(f"Total return:  {summary['total_return']:+.2%}")
    print(f"Total reward:  {summary['episode_reward']:.4f}")
    print(f"Trades:        {summary['n_trades']}")
    print(f"Commission:    {summary['total_commission']:.4f} USDT")
    print(f"Sharpe:        {summary['sharpe']:.3f}")
    print("\n✅ TradingEnv готовий!")