"""
scripts/backtest.py
-------------------
CLI для запуску backtesting навченої моделі.

Usage:
    python scripts/backtest.py
    python scripts/backtest.py --model models/checkpoints/sac_best.pt
    python scripts/backtest.py --model models/checkpoints/sac_best.pt --plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg, get_device
from agents.sac_agent import SACAgent, SACConfig
from data.pipeline import DataPipeline
from training.backtester import Backtester
from utils.logger import get_logger, setup_logger

setup_logger(log_dir="logs", level="INFO")
log = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Backtest RL Trade Bot")
    p.add_argument("--model",  type=str, default="models/checkpoints",
                   help="Шлях до директорії з моделлю")
    p.add_argument("--tag",    type=str, default="best",
                   help="Тег моделі: best | latest | step_XXXXXX")
    p.add_argument("--split",  type=str, default="test",
                   choices=["train", "val", "test"],
                   help="На якому split тестувати")
    p.add_argument("--plot",   action="store_true",
                   help="Показати equity curve у matplotlib")
    p.add_argument("--save",   type=str, default=None,
                   help="Зберегти equity curve у CSV")
    return p.parse_args()


def plot_results(bt_df, results):
    """Будує equity curve + drawdown chart."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(14, 8))
        gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1])

        # Equity curve
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(bt_df.index, bt_df["portfolio_value"], label="Bot", color="blue", linewidth=1.5)
        ax1.plot(bt_df.index, bt_df["bh_value"],        label="Buy & Hold", color="gray",
                 linewidth=1, linestyle="--", alpha=0.7)
        ax1.set_title(
            f"Equity Curve | Return: {results.total_return:+.2%} | "
            f"Sharpe: {results.sharpe_ratio:.2f} | MaxDD: {results.max_drawdown:.2%}"
        )
        ax1.set_ylabel("Portfolio Value (USDT)")
        ax1.legend()
        ax1.grid(alpha=0.3)

        # Position
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ax2.fill_between(bt_df.index, bt_df["position"], alpha=0.5, color="green")
        ax2.set_ylabel("Position (BTC %)")
        ax2.set_ylim(0, 1)
        ax2.grid(alpha=0.3)

        # Drawdown
        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        ax3.fill_between(bt_df.index, -bt_df["drawdown"] * 100, alpha=0.5, color="red")
        ax3.set_ylabel("Drawdown (%)")
        ax3.set_xlabel("Date")
        ax3.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig("logs/backtest_equity_curve.png", dpi=150, bbox_inches="tight")
        plt.show()
        log.info("📊 Графік збережено: logs/backtest_equity_curve.png")

    except ImportError:
        log.warning("matplotlib не встановлений: pip install matplotlib")


def main():
    args   = parse_args()
    device = get_device()

    # ── Дані ──────────────────────────────────────────────────
    log.info("Завантаження даних...")
    pipeline = DataPipeline()
    train_df, val_df, test_df = pipeline.run(download=False)

    split_map = {"train": train_df, "val": val_df, "test": test_df}
    df_split  = split_map[args.split]
    log.info(f"Split: {args.split} | {len(df_split):,} свічок")

    # ── Агент ─────────────────────────────────────────────────
    obs_shape = pipeline.get_obs_shape()
    agent = SACAgent(
        obs_shape=obs_shape,
        device=device,
        sac_cfg=SACConfig(buffer_size=1000, learning_starts=500),
    )

    model_path = Path(args.model)
    log.info(f"Завантаження моделі: {model_path}/sac_{args.tag}.pt")
    agent.load_actor_only(model_path, tag=args.tag)

    # ── Backtest ──────────────────────────────────────────────
    bt = Backtester(
        agent=agent,
        df=df_split,
        initial_balance=cfg.trading.initial_capital,
        commission_rate=cfg.environment.commission_rate,
        slippage=cfg.environment.slippage,
    )

    results = bt.run()
    bt.print_report(results)

    # ── Опціонально ───────────────────────────────────────────
    bt_df = bt.to_dataframe(results)

    if args.save:
        bt_df.to_csv(args.save)
        log.info(f"Equity curve збережено: {args.save}")

    if args.plot:
        plot_results(bt_df, results)


if __name__ == "__main__":
    main()