"""
data/downloader.py
------------------
Завантажує historical OHLCV дані з Binance через CCXT.
Зберігає локально у Parquet форматі для швидкого доступу.

Usage:
    python data/downloader.py
    python data/downloader.py --symbol BTC/USDT --timeframe 1h --years 3
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd
from loguru import logger

# Додаємо корінь проекту в PATH
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg, secrets


# ── Constants ────────────────────────────────────────────────────────────────

TIMEFRAME_MS = {
    "1m":  60_000,
    "5m":  300_000,
    "15m": 900_000,
    "1h":  3_600_000,
    "4h":  14_400_000,
    "1d":  86_400_000,
}

BINANCE_LIMIT = 1000   # Максимум свічок за один запит


# ── Exchange setup ────────────────────────────────────────────────────────────

def create_exchange() -> ccxt.binance:
    """Створює Binance exchange instance (read-only, без API ключів)."""
    exchange = ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    logger.info(f"Exchange: {exchange.id} | Markets loaded")
    return exchange


# ── Core download logic ───────────────────────────────────────────────────────

def fetch_ohlcv_chunk(
    exchange: ccxt.binance,
    symbol: str,
    timeframe: str,
    since_ms: int,
    limit: int = BINANCE_LIMIT,
) -> pd.DataFrame:
    """
    Завантажує один chunk OHLCV даних.
    Повертає DataFrame або порожній DF при помилці.
    """
    try:
        raw = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)
        if not raw:
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        df = df.astype(float)
        return df

    except ccxt.NetworkError as e:
        logger.warning(f"Network error: {e} — retry in 10s")
        time.sleep(10)
        return pd.DataFrame()
    except ccxt.ExchangeError as e:
        logger.error(f"Exchange error: {e}")
        return pd.DataFrame()


def download_historical(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    start_date: str = "2022-01-01",
    end_date: str | None = None,
    save_dir: str = "data/raw",
) -> pd.DataFrame:
    """
    Завантажує повний historical датасет з Binance.

    Args:
        symbol:     Торгова пара (наприклад, "BTC/USDT")
        timeframe:  Таймфрейм ("1m", "5m", "15m", "1h", "4h", "1d")
        start_date: Початкова дата (ISO формат "YYYY-MM-DD")
        end_date:   Кінцева дата (None = сьогодні)
        save_dir:   Директорія для збереження

    Returns:
        DataFrame з OHLCV даними
    """
    exchange = create_exchange()

    # Перетворення дат в мілісекунди
    start_dt  = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end_dt    = datetime.now(timezone.utc) if end_date is None else \
                datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc)
    since_ms  = int(start_dt.timestamp() * 1000)
    end_ms    = int(end_dt.timestamp() * 1000)
    tf_ms     = TIMEFRAME_MS[timeframe]

    total_candles = (end_ms - since_ms) // tf_ms
    logger.info(
        f"Завантаження: {symbol} | {timeframe} | "
        f"{start_date} → {end_date or 'now'} | "
        f"~{total_candles:,} свічок"
    )

    # ── Batch download ────────────────────────────────────────
    all_chunks: list[pd.DataFrame] = []
    current_ms = since_ms
    downloaded = 0

    while current_ms < end_ms:
        chunk = fetch_ohlcv_chunk(exchange, symbol, timeframe, current_ms)

        if chunk.empty:
            logger.warning(f"Порожній chunk на {current_ms} — зупиняємо")
            break

        # Фільтруємо дані після end_date
        chunk = chunk[chunk.index <= end_dt]
        all_chunks.append(chunk)
        downloaded += len(chunk)

        # Переходимо до наступного chunk
        last_ts_ms = int(chunk.index[-1].timestamp() * 1000)
        current_ms = last_ts_ms + tf_ms

        # Прогрес
        progress = min(100, (downloaded / total_candles) * 100)
        logger.info(f"  Завантажено: {downloaded:,} свічок ({progress:.1f}%) | "
                    f"Остання: {chunk.index[-1].strftime('%Y-%m-%d %H:%M')}")

        # Throttle: уникаємо rate limit
        time.sleep(exchange.rateLimit / 1000)

    if not all_chunks:
        logger.error("Нічого не завантажено!")
        return pd.DataFrame()

    # ── Збираємо в один DataFrame ─────────────────────────────
    df = pd.concat(all_chunks)
    df = df[~df.index.duplicated(keep="first")]   # прибираємо дублікати
    df = df.sort_index()

    logger.success(f"✅ Завантажено {len(df):,} свічок | "
                   f"{df.index[0]} → {df.index[-1]}")

    # ── Зберігаємо ───────────────────────────────────────────
    save_path = _save_parquet(df, symbol, timeframe, save_dir)
    logger.success(f"💾 Збережено: {save_path}")

    return df


# ── Incremental update ────────────────────────────────────────────────────────

def update_data(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    save_dir: str = "data/raw",
) -> pd.DataFrame:
    """
    Дозавантажує нові дані до вже існуючого файлу.
    Якщо файл не існує — завантажує з нуля.
    """
    parquet_path = _get_parquet_path(symbol, timeframe, save_dir)

    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
        last_date = existing.index[-1].strftime("%Y-%m-%d")
        logger.info(f"Оновлення існуючих даних від {last_date}")
        new_data = download_historical(symbol, timeframe, start_date=last_date, save_dir=save_dir)

        if new_data.empty:
            return existing

        # Мержимо і знімаємо дублікати
        combined = pd.concat([existing, new_data])
        combined = combined[~combined.index.duplicated(keep="last")]
        combined = combined.sort_index()
        _save_parquet(combined, symbol, timeframe, save_dir)
        logger.success(f"✅ Оновлено: +{len(new_data)} нових свічок | Всього: {len(combined):,}")
        return combined
    else:
        years = cfg.get_nested("data", "historical_years", default=3)
        start = f"{datetime.now().year - years}-01-01"
        return download_historical(symbol, timeframe, start_date=start, save_dir=save_dir)


# ── I/O helpers ──────────────────────────────────────────────────────────────

def _get_parquet_path(symbol: str, timeframe: str, save_dir: str) -> Path:
    safe_symbol = symbol.replace("/", "_")
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{safe_symbol}_{timeframe}.parquet"


def _save_parquet(df: pd.DataFrame, symbol: str, timeframe: str, save_dir: str) -> Path:
    path = _get_parquet_path(symbol, timeframe, save_dir)
    df.to_parquet(path, compression="snappy")
    return path


def load_data(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    save_dir: str = "data/raw",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """
    Завантажує дані з локального Parquet файлу.

    Args:
        start: Фільтр за датою початку (YYYY-MM-DD)
        end:   Фільтр за датою кінця   (YYYY-MM-DD)
    """
    path = _get_parquet_path(symbol, timeframe, save_dir)

    if not path.exists():
        raise FileNotFoundError(
            f"Дані не знайдено: {path}\n"
            f"Запусти: python data/downloader.py"
        )

    df = pd.read_parquet(path)

    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index <= pd.Timestamp(end, tz="UTC")]

    logger.info(f"Завантажено з диску: {len(df):,} свічок | {df.index[0]} → {df.index[-1]}")
    return df


# ── Quality checks ────────────────────────────────────────────────────────────

def validate_data(df: pd.DataFrame, timeframe: str = "1h") -> dict:
    """
    Перевіряє якість завантажених даних.
    Повертає звіт з метриками якості.
    """
    report = {
        "total_candles": len(df),
        "start": str(df.index[0]),
        "end":   str(df.index[-1]),
        "issues": [],
    }

    # 1. Пропущені свічки
    tf_ms   = TIMEFRAME_MS[timeframe]
    expected = int((df.index[-1].timestamp() - df.index[0].timestamp()) * 1000 // tf_ms) + 1
    actual   = len(df)
    missing  = expected - actual
    report["expected_candles"] = expected
    report["missing_candles"]  = missing
    if missing > 0:
        pct = missing / expected * 100
        report["issues"].append(f"Пропущено {missing} свічок ({pct:.2f}%)")

    # 2. Нульові або від'ємні ціни
    zero_prices = (df[["open", "high", "low", "close"]] <= 0).any().any()
    if zero_prices:
        report["issues"].append("Виявлено нульові/від'ємні ціни!")

    # 3. OHLC consistency: high >= low, high >= open, high >= close
    invalid_candles = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    ).sum()
    if invalid_candles > 0:
        report["issues"].append(f"{invalid_candles} некоректних OHLC свічок")

    # 4. Нульовий об'єм
    zero_volume = (df["volume"] == 0).sum()
    if zero_volume > 0:
        report["issues"].append(f"{zero_volume} свічок з нульовим volume")

    # 5. Flash crashes: close падає > 20% за одну свічку
    returns = df["close"].pct_change().abs()
    extreme = (returns > 0.20).sum()
    if extreme > 0:
        report["issues"].append(f"{extreme} екстремальних рухів (>20% за свічку)")

    report["quality"] = "✅ OK" if not report["issues"] else f"⚠️  {len(report['issues'])} проблем"
    return report


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Binance historical data downloader")
    parser.add_argument("--symbol",    default="BTC/USDT",  help="Trading pair")
    parser.add_argument("--timeframe", default="1h",         help="Candle timeframe")
    parser.add_argument("--years",     default=3, type=int,  help="Years of history")
    parser.add_argument("--update",    action="store_true",  help="Update existing data")
    parser.add_argument("--validate",  action="store_true",  help="Validate downloaded data")
    args = parser.parse_args()

    if args.update:
        df = update_data(args.symbol, args.timeframe)
    else:
        start = f"{datetime.now().year - args.years}-01-01"
        df = download_historical(args.symbol, args.timeframe, start_date=start)

    if args.validate and not df.empty:
        report = validate_data(df, args.timeframe)
        print("\n=== Data Quality Report ===")
        for k, v in report.items():
            if k != "issues":
                print(f"  {k:<22} {v}")
        if report["issues"]:
            print("  Issues:")
            for issue in report["issues"]:
                print(f"    ⚠️  {issue}")
        else:
            print("  ✅ Дані в порядку!")


if __name__ == "__main__":
    main()