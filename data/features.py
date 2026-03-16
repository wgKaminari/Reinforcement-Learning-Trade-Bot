"""
data/features.py
----------------
Feature Engineering: обчислює 45+ технічних індикаторів та статистичних features.
Всі features нормалізовані та готові для подачі в нейронну мережу.

Usage:
    from data.features import FeatureEngineer
    fe = FeatureEngineer()
    df_features = fe.compute_all(df_ohlcv)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta

warnings.filterwarnings("ignore", category=RuntimeWarning)

import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.settings import cfg
from utils.logger import get_logger

log = get_logger(__name__)


# ── FeatureEngineer ──────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Обчислює весь набір features з OHLCV даних.

    Групи features:
        1. Price-derived     — returns, log-returns, price ratios
        2. Trend             — EMA, MACD, ADX
        3. Momentum          — RSI, Stochastic, CCI, Williams %R
        4. Volatility        — Bollinger Bands, ATR, realized volatility
        5. Volume            — OBV, VWAP, volume ratios
        6. Statistical       — rolling stats, Hurst exponent
        7. Time              — hour, day_of_week (sin/cos encoded)
        8. Portfolio state   — заповнюється в environment
    """

    # Список всіх feature колонок (без portfolio state)
    FEATURE_NAMES: list[str] = []

    def __init__(self):
        self.cfg = cfg.features

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Основний метод. Приймає чистий OHLCV DataFrame,
        повертає DataFrame з усіма features.

        Args:
            df: DataFrame з колонками [open, high, low, close, volume]
                та DatetimeIndex (UTC)

        Returns:
            DataFrame з features (NaN рядки на початку видалені)
        """
        log.info(f"Feature Engineering: {len(df):,} свічок → обчислюємо features...")

        out = df.copy()

        out = self._add_price_features(out)
        out = self._add_trend_features(out)
        out = self._add_momentum_features(out)
        out = self._add_volatility_features(out)
        out = self._add_volume_features(out)
        out = self._add_statistical_features(out)
        out = self._add_time_features(out)

        # Зберігаємо список feature колонок (все крім OHLCV)
        ohlcv_cols = ["open", "high", "low", "close", "volume"]
        FeatureEngineer.FEATURE_NAMES = [c for c in out.columns if c not in ohlcv_cols]

        # Прибираємо рядки з NaN (warming period)
        before = len(out)
        out = out.dropna()
        dropped = before - len(out)

        log.info(f"Features: {len(FeatureEngineer.FEATURE_NAMES)} | "
                 f"Рядків: {len(out):,} (видалено {dropped} warming)")

        return out

    def get_feature_count(self) -> int:
        """Повертає кількість feature колонок."""
        return len(FeatureEngineer.FEATURE_NAMES)

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Price features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns, log-returns, price ratios."""

        # Log-returns (стаціонарні, preferred для ML)
        df["log_return_1"]   = np.log(df["close"] / df["close"].shift(1))
        df["log_return_4"]   = np.log(df["close"] / df["close"].shift(4))
        df["log_return_24"]  = np.log(df["close"] / df["close"].shift(24))
        df["log_return_168"] = np.log(df["close"] / df["close"].shift(168))  # 7d

        # High-Low range (нормалізований)
        df["hl_range"] = (df["high"] - df["low"]) / df["close"]

        # Close відносно High-Low діапазону (0=low, 1=high)
        denom = (df["high"] - df["low"]).replace(0, np.nan)
        df["close_position"] = (df["close"] - df["low"]) / denom
        df["close_position"] = df["close_position"].fillna(0.5)

        # Open-Close body (позитивне = bullish)
        df["body_ratio"] = (df["close"] - df["open"]) / df["close"]

        # Upper/lower wicks
        df["upper_wick"] = (df["high"] - df[["close", "open"]].max(axis=1)) / df["close"]
        df["lower_wick"] = (df[["close", "open"]].min(axis=1) - df["low"]) / df["close"]

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Trend features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """EMA, MACD, ADX."""
        close = df["close"]

        # EMA (нормалізовані відносно ціни)
        for period in self.cfg.get("ema_periods", [9, 21, 55, 200]):
            ema = ta.ema(close, length=period)
            df[f"ema_{period}_ratio"] = (close - ema) / close  # % відхилення від ціни

        # EMA cross signals
        ema_9  = ta.ema(close, length=9)
        ema_21 = ta.ema(close, length=21)
        ema_55 = ta.ema(close, length=55)
        df["ema_9_21_cross"]  = (ema_9 - ema_21) / close
        df["ema_21_55_cross"] = (ema_21 - ema_55) / close

        # MACD
        macd = ta.macd(
            close,
            fast=self.cfg.get("macd_fast", 12),
            slow=self.cfg.get("macd_slow", 26),
            signal=self.cfg.get("macd_signal", 9),
        )
        if macd is not None and not macd.empty:
            cols = macd.columns.tolist()
            df["macd"]        = macd[cols[0]] / close   # нормалізовано
            df["macd_signal"] = macd[cols[1]] / close
            df["macd_hist"]   = macd[cols[2]] / close

        # ADX (сила тренду, 0–100)
        adx = ta.adx(df["high"], df["low"], close, length=self.cfg.get("adx_period", 14))
        if adx is not None and not adx.empty:
            cols = adx.columns.tolist()
            df["adx"]     = adx[cols[0]] / 100          # нормалізовано в [0,1]
            df["dmp"]     = adx[cols[1]] / 100           # +DI
            df["dmn"]     = adx[cols[2]] / 100           # -DI
            df["adx_di_diff"] = df["dmp"] - df["dmn"]   # DI spread

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Momentum features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """RSI, Stochastic, CCI, Williams %R."""
        close = df["close"]
        high  = df["high"]
        low   = df["low"]

        # RSI (вже в [0,100] → нормалізуємо в [0,1])
        rsi = ta.rsi(close, length=self.cfg.get("rsi_period", 14))
        df["rsi"] = rsi / 100

        # RSI divergence: RSI зміна vs ціна зміна
        df["rsi_change"] = df["rsi"].diff(3)

        # Stochastic
        stoch = ta.stoch(high, low, close, k=self.cfg.get("stoch_period", 14))
        if stoch is not None and not stoch.empty:
            cols = stoch.columns.tolist()
            df["stoch_k"] = stoch[cols[0]] / 100
            df["stoch_d"] = stoch[cols[1]] / 100
            df["stoch_kd_diff"] = df["stoch_k"] - df["stoch_d"]

        # CCI (зазвичай в діапазоні [-200, +200])
        cci = ta.cci(high, low, close, length=self.cfg.get("cci_period", 20))
        df["cci"] = cci / 200   # нормалізовано (clamp нижче)

        # Williams %R (від -100 до 0 → нормалізуємо в [-1, 0])
        willr = ta.willr(high, low, close, length=14)
        df["williams_r"] = willr / 100   # [-1, 0]

        # MOM (momentum)
        df["momentum_10"] = ta.mom(close, length=10) / close

        # ROC (rate of change)
        df["roc_5"]  = ta.roc(close, length=5)  / 100
        df["roc_20"] = ta.roc(close, length=20) / 100

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Volatility features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bollinger Bands, ATR, realized volatility."""
        close = df["close"]

        # Bollinger Bands
        bb = ta.bbands(
            close,
            length=self.cfg.get("bb_period", 20),
            std=self.cfg.get("bb_std", 2.0),
        )
        if bb is not None and not bb.empty:
            cols = bb.columns.tolist()
            bb_lower = bb[cols[0]]
            bb_mid   = bb[cols[1]]
            bb_upper = bb[cols[2]]
            bb_bw    = bb[cols[3]]   # bandwidth
            bb_pct   = bb[cols[4]]   # %B

            df["bb_pct"]       = bb_pct                             # [0,1]: де ціна в BB
            df["bb_width"]     = bb_bw / close                      # ширина BB (волатильність)
            df["bb_upper_dist"]= (bb_upper - close) / close        # відстань до верхньої
            df["bb_lower_dist"]= (close - bb_lower) / close        # відстань до нижньої

        # ATR (нормалізований)
        atr = ta.atr(df["high"], df["low"], close, length=self.cfg.get("atr_period", 14))
        df["atr"] = atr / close    # % від ціни

        # ATR ratio (поточна / середня)
        df["atr_ratio"] = df["atr"] / df["atr"].rolling(50).mean()

        # Realized volatility (std log-returns)
        for window in self.cfg.get("vol_periods", [24, 168]):
            df[f"realized_vol_{window}"] = df["log_return_1"].rolling(window).std() * np.sqrt(window)

        # Volatility ratio (short vs long)
        if "realized_vol_24" in df.columns and "realized_vol_168" in df.columns:
            df["vol_ratio"] = df["realized_vol_24"] / (df["realized_vol_168"] + 1e-10)

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Volume features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """OBV, VWAP, volume ratios."""
        close  = df["close"]
        volume = df["volume"]
        high   = df["high"]
        low    = df["low"]

        # Log volume (більш стаціонарний)
        df["log_volume"] = np.log(volume + 1)

        # Volume ratio (поточний / rolling mean)
        vol_ma_24  = volume.rolling(24).mean()
        vol_ma_168 = volume.rolling(168).mean()
        df["volume_ratio_24"]  = volume / (vol_ma_24  + 1e-10)
        df["volume_ratio_168"] = volume / (vol_ma_168 + 1e-10)

        # OBV (On-Balance Volume) — нормалізований
        obv = ta.obv(close, volume)
        # Rolling Z-score нормалізація OBV
        obv_mean = obv.rolling(100).mean()
        obv_std  = obv.rolling(100).std()
        df["obv_zscore"] = (obv - obv_mean) / (obv_std + 1e-10)

        # VWAP (Volume-Weighted Average Price)
        # Resample до денного VWAP
        vwap = (close * volume).rolling(24).sum() / (volume.rolling(24).sum() + 1e-10)
        df["vwap_ratio"] = (close - vwap) / close   # % відхилення від VWAP

        # MFI (Money Flow Index)
        mfi = ta.mfi(high, low, close, volume, length=14)
        if mfi is not None:
            df["mfi"] = mfi / 100   # [0,1]

        # Price-volume correlation (підтвердження руху)
        df["pv_corr_24"] = (
            pd.concat([df["log_return_1"], df["log_volume"]], axis=1)
            .rolling(24)
            .corr()
            .unstack()
            .iloc[:, 1]   # cross-correlation
        )

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Statistical features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling stats, autocorrelation."""
        ret = df["log_return_1"]

        # Rolling skewness та kurtosis
        df["skewness_24"]  = ret.rolling(24).skew()
        df["kurtosis_24"]  = ret.rolling(24).kurt()
        df["skewness_168"] = ret.rolling(168).skew()

        # Autocorrelation (lag 1, 2)
        df["autocorr_1"] = ret.rolling(50).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 10 else 0,
            raw=False
        )
        df["autocorr_2"] = ret.rolling(50).apply(
            lambda x: x.autocorr(lag=2) if len(x) > 10 else 0,
            raw=False
        )

        # Rolling max drawdown (останні 24 свічки)
        roll_max   = df["close"].rolling(24).max()
        df["rolling_drawdown_24"] = (df["close"] - roll_max) / roll_max

        # Z-score ціни (mean reversion signal)
        close_mean = df["close"].rolling(100).mean()
        close_std  = df["close"].rolling(100).std()
        df["price_zscore"] = (df["close"] - close_mean) / (close_std + 1e-10)

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Time features
    # ─────────────────────────────────────────────────────────────────────────

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Часові features з sin/cos encoding для циклічності.
        Sin/cos: дозволяє мережі зрозуміти що 23:00 ≈ 00:00.
        """
        idx = df.index

        # Hour of day (0–23) → sin/cos
        hour = idx.hour
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

        # Day of week (0=Mon, 6=Sun) → sin/cos
        dow = idx.dayofweek
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

        # Day of month → sin/cos
        dom = idx.day
        df["dom_sin"] = np.sin(2 * np.pi * dom / 31)
        df["dom_cos"] = np.cos(2 * np.pi * dom / 31)

        # Market session (binary flags)
        df["is_asian_session"]    = ((hour >= 0)  & (hour < 8)).astype(float)
        df["is_european_session"] = ((hour >= 7)  & (hour < 16)).astype(float)
        df["is_us_session"]       = ((hour >= 13) & (hour < 22)).astype(float)
        df["is_weekend"]          = (dow >= 5).astype(float)

        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Normalization
    # ─────────────────────────────────────────────────────────────────────────

    def normalize(
        self,
        df: pd.DataFrame,
        window: int = 100,
        clip: float = 5.0,
    ) -> pd.DataFrame:
        """
        Rolling Z-score нормалізація для нестаціонарних features.
        Clip: обмежуємо до [-clip, +clip] щоб уникнути outliers.

        Не нормалізуємо features що вже в [0,1] або [-1,1]:
        rsi, stoch_k/d, bb_pct, mfi, adx, *_sin, *_cos, is_* session
        """
        skip_cols = {
            "rsi", "stoch_k", "stoch_d", "bb_pct", "mfi", "adx",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "dom_sin", "dom_cos",
            "is_asian_session", "is_european_session",
            "is_us_session", "is_weekend",
            "close_position", "williams_r",
            # OHLCV — не нормалізуємо
            "open", "high", "low", "close", "volume",
        }

        ohlcv = ["open", "high", "low", "close", "volume"]
        feature_cols = [c for c in df.columns if c not in ohlcv and c not in skip_cols]

        out = df.copy()
        for col in feature_cols:
            rolling_mean = out[col].rolling(window, min_periods=1).mean()
            rolling_std  = out[col].rolling(window, min_periods=1).std().fillna(1.0)
            out[col] = (out[col] - rolling_mean) / (rolling_std + 1e-10)
            out[col] = out[col].clip(-clip, clip)

        return out


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data.downloader import load_data
    import sys

    print("=== Feature Engineering Test ===\n")

    try:
        df_raw = load_data("BTC/USDT", "1h", start="2024-01-01", end="2024-03-31")
    except FileNotFoundError:
        print("⚠️  Локальні дані не знайдені. Завантажуємо з Binance...")
        from data.downloader import download_historical
        df_raw = download_historical("BTC/USDT", "1h", start_date="2024-01-01", end_date="2024-03-31")

    fe = FeatureEngineer()
    df_features = fe.compute_all(df_raw)
    df_normalized = fe.normalize(df_features)

    print(f"Вхід:       {len(df_raw):,} свічок, {len(df_raw.columns)} колонок")
    print(f"Вихід:      {len(df_features):,} свічок, {len(df_features.columns)} колонок")
    print(f"Features:   {fe.get_feature_count()}")
    print(f"\nПерші features:")
    for col in FeatureEngineer.FEATURE_NAMES[:10]:
        s = df_normalized[col]
        print(f"  {col:<30} mean={s.mean():+.3f}  std={s.std():.3f}  "
              f"[{s.min():.2f}, {s.max():.2f}]")
    print(f"\n  ... та ще {max(0, fe.get_feature_count()-10)} features")
    print("\n✅ Feature Engineering готовий!")