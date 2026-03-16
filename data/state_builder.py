"""
data/state_builder.py
---------------------
Перетворює DataFrame з features у тензори для RL агента.
Формує observation (state) у форматі [lookback_window × n_features].

Usage:
    from data.state_builder import StateBuilder
    sb = StateBuilder(lookback=60)
    state = sb.build(df_features, idx=100, position=0.5, balance=1000)
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import cfg
from data.features import FeatureEngineer
from utils.logger import get_logger

log = get_logger(__name__)


# ── Portfolio state ───────────────────────────────────────────────────────────

class PortfolioState(NamedTuple):
    """Поточний стан портфелю, що додається до observation."""
    position:      float   # Відносний розмір позиції [0, 1] (0 = no position)
    unrealized_pnl: float  # Нереалізований PnL у % від капіталу
    balance_ratio:  float  # Поточний баланс / початковий баланс
    drawdown:       float  # Поточний drawdown від піку [0, 1]
    time_in_trade:  float  # Кількість кроків у позиції (нормалізована)


# ── StateBuilder ──────────────────────────────────────────────────────────────

class StateBuilder:
    """
    Перетворює DataFrame features у observation для Gymnasium environment.

    State shape: (lookback_window, n_market_features + n_portfolio_features)

    Market features:  ~45 технічних та статистичних features
    Portfolio features: 5 (position, pnl, balance_ratio, drawdown, time_in_trade)
    """

    N_PORTFOLIO_FEATURES = 5

    def __init__(self, lookback: int | None = None):
        self.lookback = lookback or cfg.data.lookback_window
        self._feature_names: list[str] | None = None
        self._n_features: int | None = None

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def build(
        self,
        df: pd.DataFrame,
        idx: int,
        portfolio: PortfolioState | None = None,
    ) -> np.ndarray:
        """
        Будує observation для кроку idx.

        Args:
            df:        DataFrame з features (normalized)
            idx:       Поточний індекс (рядок у df)
            portfolio: Поточний стан портфелю

        Returns:
            np.ndarray shape (lookback, n_features), dtype float32
        """
        # ── Ринкові features (window × market_features) ───────────────────
        feature_cols = self._get_feature_cols(df)

        # Якщо idx < lookback — беремо скільки є і доповнюємо нулями зліва
        start        = max(0, idx - self.lookback)
        window       = df.iloc[start:idx][feature_cols]
        window_array = window.values.astype(np.float32)   # (available, n_market)

        if len(window_array) < self.lookback:
            # Zero-padding зліва (для малих датасетів або початку епізоду)
            pad_rows     = self.lookback - len(window_array)
            padding      = np.zeros((pad_rows, window_array.shape[1]), dtype=np.float32)
            market_array = np.concatenate([padding, window_array], axis=0)
        else:
            market_array = window_array   # (lookback, n_market)

        # ── Portfolio state (додаємо до кожного кроку вікна) ──────────────
        if portfolio is not None:
            port_vec  = self._portfolio_to_array(portfolio)      # (5,)
            port_tile = np.tile(port_vec, (self.lookback, 1))    # (lookback, 5)
            state     = np.concatenate([market_array, port_tile], axis=1)
        else:
            state = market_array

        # ── NaN/Inf safeguard ─────────────────────────────────────────────
        state = np.nan_to_num(state, nan=0.0, posinf=5.0, neginf=-5.0)

        return state.astype(np.float32)

    def get_observation_shape(self, df: pd.DataFrame) -> tuple[int, int]:
        """Повертає (lookback, n_total_features)."""
        n_market = len(self._get_feature_cols(df))
        n_total  = n_market + self.N_PORTFOLIO_FEATURES
        return (self.lookback, n_total)

    def build_batch(
        self,
        df: pd.DataFrame,
        indices: list[int],
        portfolios: list[PortfolioState] | None = None,
    ) -> np.ndarray:
        """
        Батчева побудова observations.

        Returns:
            np.ndarray shape (batch_size, lookback, n_features)
        """
        states = []
        for i, idx in enumerate(indices):
            portfolio = portfolios[i] if portfolios else None
            states.append(self.build(df, idx, portfolio))
        return np.stack(states, axis=0)

    def to_tensor(self, state: np.ndarray, device: str = "cuda") -> torch.Tensor:
        """
        Конвертує numpy observation у PyTorch тензор на GPU.

        Args:
            state:  np.ndarray (lookback, n_features) або (batch, lookback, n_features)
            device: 'cuda' або 'cpu'

        Returns:
            torch.Tensor на вказаному device
        """
        t = torch.from_numpy(state).float()
        if device == "cuda" and torch.cuda.is_available():
            t = t.cuda()
        return t

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """Повертає список колонок features (без OHLCV)."""
        if self._feature_names is None:
            ohlcv = {"open", "high", "low", "close", "volume"}
            self._feature_names = [c for c in df.columns if c not in ohlcv]
        return self._feature_names

    @staticmethod
    def _portfolio_to_array(p: PortfolioState) -> np.ndarray:
        """Перетворює PortfolioState у numpy вектор."""
        return np.array([
            p.position,
            np.clip(p.unrealized_pnl, -1.0, 1.0),   # обмеження
            np.clip(p.balance_ratio,   0.0, 3.0),
            np.clip(p.drawdown,        0.0, 1.0),
            np.clip(p.time_in_trade,   0.0, 1.0),
        ], dtype=np.float32)


# ── DataSplit ─────────────────────────────────────────────────────────────────

class DataSplit:
    """
    Розбиває DataFrame на train / validation / test сети.
    Використовується для walk-forward validation.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def time_split(
        self,
        train_end:  str,
        val_end:    str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Простий time-based split.

        Args:
            train_end: Кінець train сету (YYYY-MM-DD)
            val_end:   Кінець validation сету (YYYY-MM-DD)

        Returns:
            (train_df, val_df, test_df)
        """
        df = self.df
        train = df[df.index <  pd.Timestamp(train_end, tz="UTC")]
        val   = df[(df.index >= pd.Timestamp(train_end, tz="UTC")) &
                   (df.index <  pd.Timestamp(val_end, tz="UTC"))]
        test  = df[df.index >= pd.Timestamp(val_end, tz="UTC")]

        log.info(
            f"Data split: "
            f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,}"
        )
        return train, val, test

    def walk_forward_splits(
        self,
        train_months: int = 12,
        val_months:   int = 3,
        step_months:  int = 1,
    ) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Walk-forward validation splits.

        Схема (приклад з train=6міс, val=1міс, step=1міс):
          Split 1: Train [Jan–Jun] → Val [Jul]
          Split 2: Train [Feb–Jul] → Val [Aug]
          Split 3: Train [Mar–Aug] → Val [Sep]
          ...

        Returns:
            Список (train_df, val_df) пар
        """
        splits = []
        start = self.df.index[0]
        end   = self.df.index[-1]

        current = start + pd.DateOffset(months=train_months)

        while current + pd.DateOffset(months=val_months) <= end:
            train_start = current - pd.DateOffset(months=train_months)
            val_end_dt  = current + pd.DateOffset(months=val_months)

            train = self.df[(self.df.index >= train_start) &
                            (self.df.index <  current)]
            val   = self.df[(self.df.index >= current) &
                            (self.df.index <  val_end_dt)]

            if len(train) > 0 and len(val) > 0:
                splits.append((train, val))

            current += pd.DateOffset(months=step_months)

        log.info(f"Walk-forward: {len(splits)} splits | "
                 f"train={train_months}m val={val_months}m step={step_months}m")
        return splits


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== StateBuilder Test ===\n")

    # Генеруємо synthetic дані для тесту
    n = 500
    dates = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    np.random.seed(42)
    close = 40000 + np.cumsum(np.random.randn(n) * 100)
    df_mock = pd.DataFrame({
        "open":   close + np.random.randn(n) * 50,
        "high":   close + np.abs(np.random.randn(n) * 80),
        "low":    close - np.abs(np.random.randn(n) * 80),
        "close":  close,
        "volume": np.abs(np.random.randn(n) * 1000 + 5000),
    }, index=dates)

    # Feature engineering
    from data.features import FeatureEngineer
    fe = FeatureEngineer()
    df_feat = fe.compute_all(df_mock)
    df_norm = fe.normalize(df_feat)

    # StateBuilder
    sb = StateBuilder(lookback=60)
    obs_shape = sb.get_observation_shape(df_norm)
    print(f"Observation shape: {obs_shape}")
    print(f"  lookback:         {obs_shape[0]} свічок")
    print(f"  features/step:    {obs_shape[1]}")
    print(f"  market features:  {obs_shape[1] - StateBuilder.N_PORTFOLIO_FEATURES}")
    print(f"  portfolio feats:  {StateBuilder.N_PORTFOLIO_FEATURES}")

    portfolio = PortfolioState(
        position=0.5,
        unrealized_pnl=0.02,
        balance_ratio=1.02,
        drawdown=0.01,
        time_in_trade=0.1,
    )

    state = sb.build(df_norm, idx=100, portfolio=portfolio)
    print(f"\nSample state:")
    print(f"  shape:   {state.shape}")
    print(f"  dtype:   {state.dtype}")
    print(f"  min/max: {state.min():.3f} / {state.max():.3f}")
    print(f"  has NaN: {np.isnan(state).any()}")

    # GPU тест
    if torch.cuda.is_available():
        t = sb.to_tensor(state, device="cuda")
        print(f"\nGPU tensor:")
        print(f"  shape:  {t.shape}")
        print(f"  device: {t.device}")
        print(f"  dtype:  {t.dtype}")

    # Walk-forward splits
    ds = DataSplit(df_norm)
    splits = ds.walk_forward_splits(train_months=3, val_months=1, step_months=1)
    print(f"\nWalk-forward splits: {len(splits)}")
    for i, (tr, vl) in enumerate(splits[:3]):
        print(f"  Split {i+1}: train={len(tr)} | val={len(vl)}")

    print("\n✅ StateBuilder готовий!")