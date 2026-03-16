"""
data/pipeline.py
----------------
Оркеструє весь Data Pipeline: завантаження → features → нормалізація → split.
Один виклик щоб отримати дані готові для тренування.

Usage:
    from data.pipeline import DataPipeline
    pipeline = DataPipeline()
    train_df, val_df, test_df = pipeline.run()
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg
from data.downloader import load_data, update_data, validate_data
from data.features import FeatureEngineer
from data.state_builder import DataSplit, StateBuilder
from utils.logger import get_logger

log = get_logger(__name__)


class DataPipeline:
    """
    Повний Data Pipeline від сирих свічок до готових тензорів.

    Використання:
        pipeline = DataPipeline()

        # Перший запуск (завантажує дані)
        train, val, test = pipeline.run(download=True)

        # Подальші запуски (тільки оновлення)
        train, val, test = pipeline.run(download=False)
    """

    def __init__(self):
        self.symbol    = cfg.trading.symbol
        self.timeframe = cfg.trading.timeframe
        self.fe        = FeatureEngineer()
        self.sb        = StateBuilder()

        # Кешовані дані
        self._raw_df:  pd.DataFrame | None = None
        self._feat_df: pd.DataFrame | None = None

    def run(
        self,
        download: bool = False,
        normalize: bool = True,
        validate: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Запускає повний pipeline.

        Args:
            download:  True = перезавантажити дані з Binance
            normalize: True = застосувати rolling Z-score нормалізацію
            validate:  True = перевірити якість даних

        Returns:
            (train_df, val_df, test_df) — DataFrames з features
        """
        log.info(f"Pipeline: {self.symbol} | {self.timeframe}")

        # ── Step 1: Data ───────────────────────────────────────
        log.info("Step 1/4: Завантаження даних...")
        if download:
            raw = update_data(self.symbol, self.timeframe)
        else:
            raw = load_data(self.symbol, self.timeframe)
        self._raw_df = raw

        # ── Step 2: Validate ───────────────────────────────────
        if validate:
            log.info("Step 2/4: Валідація даних...")
            report = validate_data(raw, self.timeframe)
            log.info(f"  Якість: {report['quality']}")
            if report["issues"]:
                for issue in report["issues"]:
                    log.warning(f"  ⚠️  {issue}")

        # ── Step 3: Features ───────────────────────────────────
        log.info("Step 3/4: Feature Engineering...")
        feat_df = self.fe.compute_all(raw)

        if normalize:
            feat_df = self.fe.normalize(feat_df)

        self._feat_df = feat_df
        obs_shape = self.sb.get_observation_shape(feat_df)
        log.info(f"  Observation shape: {obs_shape}")

        # ── Step 4: Split ──────────────────────────────────────
        log.info("Step 4/4: Train/Val/Test split...")
        splitter = DataSplit(feat_df)
        train, val, test = splitter.time_split(
            train_end=cfg.data.train_end,
            val_end=cfg.data.val_end,      # виправлено: val_start → val_end
        )

        # Перевіряємо мінімальний розмір
        min_size = cfg.data.lookback_window + 100
        for name, subset in [("train", train), ("val", val), ("test", test)]:
            if len(subset) < min_size:
                log.warning(f"⚠️  {name} set занадто малий: {len(subset)} < {min_size}")

        log.success(
            f"✅ Pipeline готовий | "
            f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}"
        )

        return train, val, test

    def get_obs_shape(self) -> tuple[int, int]:
        """Повертає observation shape після запуску pipeline."""
        if self._feat_df is None:
            raise RuntimeError("Спочатку запусти pipeline.run()")
        return self.sb.get_observation_shape(self._feat_df)

    def get_feature_names(self) -> list[str]:
        """Повертає список feature колонок."""
        return FeatureEngineer.FEATURE_NAMES

    @property
    def raw_df(self) -> pd.DataFrame:
        if self._raw_df is None:
            raise RuntimeError("Спочатку запусти pipeline.run()")
        return self._raw_df

    @property
    def feature_df(self) -> pd.DataFrame:
        if self._feat_df is None:
            raise RuntimeError("Спочатку запусти pipeline.run()")
        return self._feat_df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Data Pipeline")
    parser.add_argument("--download", action="store_true", help="Re-download data")
    parser.add_argument("--no-normalize", action="store_true")
    args = parser.parse_args()

    pipeline = DataPipeline()
    train, val, test = pipeline.run(
        download=args.download,
        normalize=not args.no_normalize,
    )

    print("\n=== Pipeline Summary ===")
    print(f"Symbol:    {pipeline.symbol}")
    print(f"Timeframe: {pipeline.timeframe}")
    print(f"Features:  {len(pipeline.get_feature_names())}")
    print(f"Obs shape: {pipeline.get_obs_shape()}")
    print(f"\nTrain: {train.index[0].date()} → {train.index[-1].date()} ({len(train):,})")
    print(f"Val:   {val.index[0].date()} → {val.index[-1].date()} ({len(val):,})")
    print(f"Test:  {test.index[0].date()} → {test.index[-1].date()} ({len(test):,})")