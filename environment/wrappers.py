"""
environment/wrappers.py
-----------------------
Gymnasium wrappers що додають функціональність до TradingEnv.

Wrappers:
    - EpisodeStatsWrapper:  Збирає та логує статистику епізодів
    - ActionSmoothingWrapper: Згладжує різкі зміни позиції
    - PositionThresholdWrapper: Мінімальний поріг для зміни позиції

Фабрика:
    - make_env():  Створює готовий env зі всіма wrappers

Usage:
    from environment.wrappers import make_env
    env = make_env(df_train, rank=0)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg
from environment.trading_env import TradingEnv
from utils.logger import get_logger

log = get_logger(__name__)


# ── EpisodeStatsWrapper ───────────────────────────────────────────────────────

class EpisodeStatsWrapper(gym.Wrapper):
    """
    Збирає статистику по кожному епізоду та логує її.
    Додає episode summary до info при terminated/truncated.
    """

    def __init__(self, env: TradingEnv, log_every: int = 10):
        super().__init__(env)
        self._episode_count = 0
        self._log_every     = log_every

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            self._episode_count += 1
            summary = self.env.unwrapped.get_episode_summary()
            info["episode_summary"] = summary

            if self._episode_count % self._log_every == 0:
                log.info(
                    f"Episode {self._episode_count:>4} | "
                    f"Return: {summary['total_return']:>+7.2%} | "
                    f"Sharpe: {summary['sharpe']:>+6.3f} | "
                    f"Trades: {summary['n_trades']:>3} | "
                    f"MaxDD: {summary['max_drawdown']:>.4f}"
                )

        return obs, reward, terminated, truncated, info


# ── ActionSmoothingWrapper ────────────────────────────────────────────────────

class ActionSmoothingWrapper(gym.ActionWrapper):
    """
    Згладжує дії агента — запобігає різким змінам позиції
    що є нереалістичними та дорогими (комісії).

    Нова позиція = alpha × old_position + (1 - alpha) × target_position
    """

    def __init__(self, env: gym.Env, alpha: float = 0.7):
        """
        Args:
            alpha: Коефіцієнт згладжування [0, 1].
                   0.0 = без згладжування
                   0.9 = дуже плавні зміни
        """
        super().__init__(env)
        self.alpha = alpha
        self._smoothed_action = np.array([0.0], dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._smoothed_action = np.array([0.0], dtype=np.float32)
        return obs, info

    def action(self, action: np.ndarray) -> np.ndarray:
        """Застосовує EMA згладжування до action."""
        self._smoothed_action = (
            self.alpha * self._smoothed_action +
            (1 - self.alpha) * action
        )
        return self._smoothed_action.astype(np.float32)


# ── PositionThresholdWrapper ──────────────────────────────────────────────────

class PositionThresholdWrapper(gym.ActionWrapper):
    """
    Застосовує мінімальний поріг для зміни позиції.
    Якщо зміна менша за threshold — зберігаємо поточну позицію.

    Це запобігає надмірній торгівлі (overtrading).
    """

    def __init__(self, env: gym.Env, threshold: float = 0.05):
        """
        Args:
            threshold: Мінімальна зміна позиції для виконання trade (5%)
        """
        super().__init__(env)
        self.threshold       = threshold
        self._current_action = np.array([0.0], dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._current_action = np.array([0.0], dtype=np.float32)
        return obs, info

    def action(self, action: np.ndarray) -> np.ndarray:
        delta = abs(action[0] - self._current_action[0])
        if delta < self.threshold:
            return self._current_action.copy()
        self._current_action = action.astype(np.float32)
        return self._current_action


# ── Factory ───────────────────────────────────────────────────────────────────

def make_env(
    df: pd.DataFrame,
    rank: int = 0,
    seed: int = 42,
    initial_balance: float | None = None,
    reward_type: str | None = None,
    use_smoothing: bool = False,
    use_threshold: bool = True,
    log_dir: str | None = None,
) -> Callable[[], gym.Env]:
    """
    Фабрична функція для створення env з усіма wrappers.
    Повертає callable — потрібно для VecEnv.

    Args:
        df:              DataFrame з features
        rank:            Індекс паралельного env (для seed)
        seed:            Base seed
        initial_balance: Початковий баланс
        reward_type:     Тип reward функції
        use_smoothing:   Застосувати ActionSmoothing
        use_threshold:   Застосувати PositionThreshold
        log_dir:         Директорія для Monitor логів

    Returns:
        Callable що повертає готовий Gymnasium env

    Usage:
        env_fn = make_env(df_train, rank=0)
        env = env_fn()
    """
    def _init() -> gym.Env:
        env = TradingEnv(
            df=df,
            initial_balance=initial_balance or cfg.trading.initial_capital,
            commission_rate=cfg.environment.commission_rate,
            slippage=cfg.environment.slippage,
            max_steps=cfg.environment.episode_length,
            lookback=cfg.data.lookback_window,
            reward_type=reward_type or cfg.environment.reward_type,
            random_start=True,
        )

        # Action wrappers (порядок важливий!)
        if use_threshold:
            env = PositionThresholdWrapper(env, threshold=0.05)
        if use_smoothing:
            env = ActionSmoothingWrapper(env, alpha=0.6)

        # Stats wrapper
        env = EpisodeStatsWrapper(env, log_every=20)

        # SB3 Monitor wrapper (зберігає episode stats у CSV)
        if log_dir:
            import os
            os.makedirs(log_dir, exist_ok=True)
            env = Monitor(env, filename=f"{log_dir}/rank_{rank}")
        else:
            env = Monitor(env)

        env.reset(seed=seed + rank)
        return env

    return _init


def make_vec_env(
    df: pd.DataFrame,
    n_envs: int | None = None,
    seed: int = 42,
    use_subprocess: bool = False,
    **make_env_kwargs,
) -> DummyVecEnv | SubprocVecEnv:
    """
    Створює векторизований environment для паралельного тренування.

    Args:
        df:             DataFrame з features
        n_envs:         Кількість паралельних environments
        seed:           Base seed
        use_subprocess: True = SubprocVecEnv (окремі процеси, швидше)
                        False = DummyVecEnv (один процес, простіше для debug)

    Returns:
        VecEnv готовий для SB3 тренування

    Примітка:
        Для RTX 3050 (4GB) рекомендуємо n_envs=4 з DummyVecEnv.
        SubprocVecEnv швидший але жере більше RAM.
    """
    n_envs = n_envs or cfg.environment.n_envs

    env_fns = [
        make_env(df, rank=i, seed=seed, **make_env_kwargs)
        for i in range(n_envs)
    ]

    if use_subprocess and n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
        log.info(f"SubprocVecEnv: {n_envs} environments (multiprocess)")
    else:
        vec_env = DummyVecEnv(env_fns)
        log.info(f"DummyVecEnv: {n_envs} environments (single process)")

    return vec_env


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Wrappers Test ===\n")

    np.random.seed(42)
    n = 800
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 40000 + np.cumsum(np.random.randn(n) * 150)

    df_mock = pd.DataFrame({
        "open":   close + np.random.randn(n) * 50,
        "high":   close + np.abs(np.random.randn(n) * 80),
        "low":    close - np.abs(np.random.randn(n) * 80),
        "close":  close,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000),
    }, index=dates)

    from data.features import FeatureEngineer
    fe     = FeatureEngineer()
    df_feat = fe.compute_all(df_mock)
    df_norm = fe.normalize(df_feat)

    # ── Single env ────────────────────────────────────────────
    print("1. Single env (make_env):")
    env_fn = make_env(df_norm, rank=0, use_threshold=True)
    env    = env_fn()
    obs, info = env.reset()
    print(f"   obs shape: {obs.shape}")

    for _ in range(10):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    print(f"   OK ✅")

    # ── VecEnv ────────────────────────────────────────────────
    print("\n2. VecEnv (4 паралельних env):")
    vec_env = make_vec_env(df_norm, n_envs=4, use_subprocess=False)
    obs     = vec_env.reset()
    print(f"   obs shape: {obs.shape}")   # (4, lookback, features)

    for _ in range(5):
        actions = np.array([vec_env.action_space.sample() for _ in range(4)])
        obs, rewards, dones, infos = vec_env.step(actions)
    vec_env.close()
    print(f"   OK ✅")

    print("\n✅ Wrappers готові!")