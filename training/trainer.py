"""
training/trainer.py
-------------------
Основний цикл тренування SAC агента.
Зв'язує Environment + Agent + Logging + Checkpoints в єдиний pipeline.

Usage:
    from training.trainer import Trainer
    trainer = Trainer()
    trainer.train(total_steps=2_000_000)

або через CLI:
    python scripts/train.py
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import sys
sys.path.append(str(Path(__file__).parent.parent))

from agents.sac_agent import SACAgent, SACConfig
from config.settings import cfg, get_device
from data.pipeline import DataPipeline
from environment.wrappers import make_env
from utils.logger import get_logger

log = get_logger(__name__)


class Trainer:
    """
    Оркеструє тренування SAC агента.

    Фази:
        1. Data Pipeline    — завантаження та підготовка даних
        2. Warm-up          — заповнення Replay Buffer випадковими діями
        3. Training Loop    — чергування collect → train → evaluate
        4. Evaluation       — валідація на hold-out даних
        5. Checkpointing    — збереження кращих моделей
    """

    def __init__(
        self,
        total_steps:   int | None = None,
        eval_freq:     int | None = None,
        save_freq:     int | None = None,
        log_dir:       str = "logs",
        model_dir:     str = "models",
        device:        str | None = None,
    ):
        self.total_steps = total_steps or cfg.agent.total_timesteps
        self.eval_freq   = eval_freq   or cfg.agent.eval_freq
        self.save_freq   = save_freq   or cfg.agent.save_freq
        self.log_dir     = Path(log_dir)
        self.model_dir   = Path(model_dir)
        self.device      = device or get_device()

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Ці поля заповнюються в setup()
        self.agent:      SACAgent | None = None
        self.train_env   = None
        self.val_env     = None
        self.writer:     SummaryWriter | None = None

        # Tracking
        self._best_val_return = -np.inf
        self._ep_rewards:   deque = deque(maxlen=50)
        self._ep_returns:   deque = deque(maxlen=50)
        self._ep_sharpes:   deque = deque(maxlen=50)

    # ─────────────────────────────────────────────────────────────────────────
    # Setup
    # ─────────────────────────────────────────────────────────────────────────

    def setup(self, download_data: bool = False) -> None:
        """
        Ініціалізує всі компоненти перед тренуванням.
        Викликається автоматично з train() якщо не викликати вручну.
        """
        log.info("=" * 60)
        log.info("  RL Trade Bot — Setup")
        log.info("=" * 60)

        # ── 1. Data ───────────────────────────────────────────
        log.info("Крок 1/4: Завантаження даних...")
        pipeline = DataPipeline()
        train_df, val_df, _ = pipeline.run(download=download_data)
        obs_shape = pipeline.get_obs_shape()
        log.info(f"  obs_shape: {obs_shape} | train: {len(train_df):,} | val: {len(val_df):,}")

        # ── 2. Environments ───────────────────────────────────
        log.info("Крок 2/4: Ініціалізація environments...")
        train_env_fn = make_env(
            df=train_df,
            rank=0,
            seed=cfg.get_nested("seed", default=42),
            log_dir=str(self.log_dir / "monitor"),
            use_threshold=True,
        )
        self.train_env = train_env_fn()

        val_env_fn = make_env(
            df=val_df,
            rank=0,
            seed=0,
            use_threshold=True,
        )
        self.val_env = val_env_fn()

        # ── 3. Agent ──────────────────────────────────────────
        log.info("Крок 3/4: Ініціалізація SAC агента...")
        sac_cfg = SACConfig(
            actor_lr=cfg.agent.learning_rate,
            critic_lr=cfg.agent.learning_rate,
            gamma=cfg.agent.gamma,
            tau=cfg.agent.tau,
            batch_size=cfg.agent.batch_size,
            buffer_size=cfg.agent.buffer_size,
            learning_starts=cfg.agent.learning_starts,
            feature_dim=128,
            hidden_dim=256,
            auto_entropy=True,
            target_entropy=-1.0,
            use_amp=cfg.gpu.mixed_precision,
        )
        self.agent = SACAgent(
            obs_shape=obs_shape,
            action_dim=1,
            device=self.device,
            sac_cfg=sac_cfg,
        )

        # ── 4. TensorBoard ────────────────────────────────────
        log.info("Крок 4/4: TensorBoard...")
        tb_dir = self.log_dir / "tensorboard"
        self.writer = SummaryWriter(str(tb_dir))
        log.info(f"  TensorBoard: tensorboard --logdir {tb_dir}")

        log.info("=" * 60)
        log.info("  Setup завершено! Починаємо тренування...")
        log.info("=" * 60)

    # ─────────────────────────────────────────────────────────────────────────
    # Main training loop
    # ─────────────────────────────────────────────────────────────────────────

    def train(self, total_steps: int | None = None, download_data: bool = False) -> None:
        """
        Запускає повний цикл тренування.

        Args:
            total_steps:   Загальна кількість environment steps
            download_data: True = оновити дані з Binance
        """
        if self.agent is None:
            self.setup(download_data=download_data)

        total_steps = total_steps or self.total_steps

        log.info(f"Тренування: {total_steps:,} steps | device: {self.device}")

        obs, _    = self.train_env.reset()
        ep_reward = 0.0
        ep_steps  = 0
        start_time = time.time()

        for step in range(1, total_steps + 1):

            # ── Collect: один крок в environment ─────────────
            action = self.agent.select_action(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = self.train_env.step(action)
            done = terminated or truncated

            # Зберігаємо в Replay Buffer
            # При truncated (timeout) — не зберігаємо done=True
            # щоб не порушувати Bellman equation
            self.agent.replay_buffer.add(
                obs=obs,
                action=action,
                reward=reward,
                next_obs=next_obs,
                done=float(terminated),   # тільки terminal, не truncated
            )

            obs        = next_obs
            ep_reward += reward
            ep_steps  += 1
            self.agent._total_steps = step

            # Скидаємо environment при завершенні епізоду
            if done:
                self._ep_rewards.append(ep_reward)
                if "episode_summary" in info:
                    summary = info["episode_summary"]
                    self._ep_returns.append(summary["total_return"])
                    self._ep_sharpes.append(summary["sharpe"])

                obs, _    = self.train_env.reset()
                ep_reward = 0.0
                ep_steps  = 0
                self.agent._episode_count += 1

            # ── Train: оновлення мереж ────────────────────────
            if step >= cfg.agent.learning_starts:
                for _ in range(cfg.agent.gradient_steps):
                    metrics = self.agent.train_step()
                    if metrics and step % 1000 == 0:
                        self._log_train_metrics(metrics, step)

            # ── Logging кожні 5000 кроків ─────────────────────
            if step % 5000 == 0:
                self._log_progress(step, total_steps, start_time)

            # ── Evaluation ────────────────────────────────────
            if step % self.eval_freq == 0:
                val_return = self._evaluate(n_episodes=5)
                self._log_eval(val_return, step)

                # Зберігаємо кращу модель
                if val_return > self._best_val_return:
                    self._best_val_return = val_return
                    self.agent.save(self.model_dir / "checkpoints", tag="best")
                    log.info(f"  🏆 Нова краща модель! val_return={val_return:+.2%}")

            # ── Checkpoint ────────────────────────────────────
            if step % self.save_freq == 0:
                self.agent.save(
                    self.model_dir / "checkpoints",
                    tag=f"step_{step}"
                )

        # ── Фінальне збереження ───────────────────────────────
        self.agent.save(self.model_dir / "final", tag="latest")
        elapsed = time.time() - start_time
        log.info(f"✅ Тренування завершено! {total_steps:,} steps за {elapsed/3600:.1f}h")
        log.info(f"   Краща val return: {self._best_val_return:+.2%}")

        if self.writer:
            self.writer.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def _evaluate(self, n_episodes: int = 5) -> float:
        """
        Запускає n_episodes на validation environment.
        Повертає середній total_return.
        """
        self.agent.set_training_mode(False)
        returns = []

        for _ in range(n_episodes):
            obs, _      = self.val_env.reset()
            done        = False
            ep_return   = 0.0
            start_val   = None
            final_val   = None

            while not done:
                action = self.agent.select_action(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.val_env.step(action)
                done = terminated or truncated

                if start_val is None:
                    start_val = info.get("portfolio_value", 1000.0)
                final_val = info.get("portfolio_value", start_val)

            if start_val and final_val:
                ep_return = (final_val / start_val) - 1.0
            returns.append(ep_return)

        self.agent.set_training_mode(True)
        return float(np.mean(returns))

    # ─────────────────────────────────────────────────────────────────────────
    # Logging
    # ─────────────────────────────────────────────────────────────────────────

    def _log_train_metrics(self, metrics: dict, step: int) -> None:
        """Записує train метрики у TensorBoard."""
        if not self.writer:
            return
        for k, v in metrics.items():
            self.writer.add_scalar(f"train/{k}", v, step)

    def _log_eval(self, val_return: float, step: int) -> None:
        """Записує eval метрики."""
        log.info(
            f"[Eval @ {step:,}] "
            f"val_return={val_return:+.2%} | "
            f"best={self._best_val_return:+.2%}"
        )
        if self.writer:
            self.writer.add_scalar("eval/val_return", val_return, step)

    def _log_progress(self, step: int, total_steps: int, start_time: float) -> None:
        """Виводить прогрес у консоль."""
        elapsed  = time.time() - start_time
        pct      = step / total_steps * 100
        sps      = step / elapsed     # steps per second
        eta_sec  = (total_steps - step) / max(sps, 1)

        mean_ret = np.mean(self._ep_returns)  if self._ep_returns  else 0.0
        mean_sh  = np.mean(self._ep_sharpes)  if self._ep_sharpes  else 0.0
        buf_size = self.agent.buffer_size

        # VRAM
        vram_str = ""
        if self.device == "cuda":
            used  = torch.cuda.memory_allocated() / 1024 / 1024
            total = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
            vram_str = f" | VRAM: {used:.0f}/{total:.0f}MB"

        log.info(
            f"Step {step:>8,}/{total_steps:,} ({pct:.1f}%) | "
            f"{sps:.0f} steps/s | ETA: {eta_sec/60:.0f}m | "
            f"return={mean_ret:+.2%} | sharpe={mean_sh:.2f} | "
            f"buf={buf_size:,}{vram_str}"
        )

        if self.writer:
            self.writer.add_scalar("progress/steps_per_sec", sps, step)
            self.writer.add_scalar("train/mean_return",      mean_ret, step)
            self.writer.add_scalar("train/mean_sharpe",      mean_sh,  step)
            self.writer.add_scalar("train/buffer_size",      buf_size, step)
            if self.device == "cuda":
                self.writer.add_scalar(
                    "system/vram_mb",
                    torch.cuda.memory_allocated() / 1024 / 1024,
                    step
                )