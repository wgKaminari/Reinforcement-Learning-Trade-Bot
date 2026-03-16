"""
scripts/train.py
----------------
CLI точка входу для запуску тренування.

Usage:
    # Запуск з налаштуваннями з config.yaml
    python scripts/train.py

    # З кастомними параметрами
    python scripts/train.py --steps 500000 --download

    # Відновлення тренування з checkpoint
    python scripts/train.py --resume models/checkpoints/sac_step_500000.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from config.settings import cfg, validate_secrets, get_device
from training.trainer import Trainer
from utils.logger import get_logger, setup_logger

setup_logger(log_dir="logs", level="INFO")
log = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train RL Trade Bot")
    p.add_argument("--steps",    type=int,  default=None,  help="Total training steps")
    p.add_argument("--download", action="store_true",      help="Re-download market data")
    p.add_argument("--resume",   type=str,  default=None,  help="Path to checkpoint to resume from")
    p.add_argument("--eval-only",action="store_true",      help="Only run evaluation (no training)")
    p.add_argument("--device",   type=str,  default=None,  help="cuda | cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or get_device()

    log.info("=" * 60)
    log.info("  🤖  RL Trade Bot — Training")
    log.info("=" * 60)
    log.info(f"  Symbol:    {cfg.trading.symbol}")
    log.info(f"  Timeframe: {cfg.trading.timeframe}")
    log.info(f"  Device:    {device}")
    log.info(f"  Steps:     {args.steps or cfg.agent.total_timesteps:,}")

    # Перевіряємо API ключі (потрібні якщо download=True)
    if args.download:
        validate_secrets()

    trainer = Trainer(
        total_steps=args.steps,
        device=device,
        log_dir="logs",
        model_dir="models",
    )

    if args.resume:
        log.info(f"Відновлення з checkpoint: {args.resume}")
        trainer.setup(download_data=args.download)
        checkpoint_path = Path(args.resume)
        trainer.agent.load(checkpoint_path.parent, tag=checkpoint_path.stem.replace("sac_", ""))

    if args.eval_only:
        trainer.setup(download_data=False)
        val_return = trainer._evaluate(n_episodes=10)
        log.info(f"Evaluation result: {val_return:+.2%}")
    else:
        trainer.train(
            total_steps=args.steps,
            download_data=args.download,
        )


if __name__ == "__main__":
    main()