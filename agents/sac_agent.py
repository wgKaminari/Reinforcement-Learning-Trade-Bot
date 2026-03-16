"""
agents/sac_agent.py  — ОНОВЛЕНА ВЕРСІЯ
---------------------------------------
Додано три механізми захисту від деградації:
1. EntropyGuard       — не дає alpha впасти нижче мінімуму
2. log_alpha floor    — hard clamp після кожного gradient step
3. Policy std monitor — детектує constant policy і робить reset
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

import sys
sys.path.append(str(Path(__file__).parent.parent))

from agents.networks import CNNGRUExtractor, ActorNetwork, CriticNetwork
from config.settings import cfg
from utils.logger import get_logger

log = get_logger(__name__)


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple, action_dim: int = 1):
        self.capacity   = capacity
        self.obs_shape  = obs_shape
        self.action_dim = action_dim
        self._ptr       = 0
        self._size      = 0
        self._obs      = np.zeros((capacity, *obs_shape),  dtype=np.float32)
        self._next_obs = np.zeros((capacity, *obs_shape),  dtype=np.float32)
        self._actions  = np.zeros((capacity, action_dim),  dtype=np.float32)
        self._rewards  = np.zeros((capacity, 1),           dtype=np.float32)
        self._dones    = np.zeros((capacity, 1),           dtype=np.float32)
        log.info(f"ReplayBuffer | capacity: {capacity:,} | RAM: ~{self._obs.nbytes*2/1e9:.1f} GB")

    def add(self, obs, action, reward, next_obs, done):
        self._obs[self._ptr]      = obs
        self._next_obs[self._ptr] = next_obs
        self._actions[self._ptr]  = action
        self._rewards[self._ptr]  = reward
        self._dones[self._ptr]    = float(done)
        self._ptr  = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, device: str = "cuda") -> dict:
        idx = np.random.randint(0, self._size, size=batch_size)
        return {
            "obs":      torch.FloatTensor(self._obs[idx]).to(device),
            "actions":  torch.FloatTensor(self._actions[idx]).to(device),
            "rewards":  torch.FloatTensor(self._rewards[idx]).to(device),
            "next_obs": torch.FloatTensor(self._next_obs[idx]).to(device),
            "dones":    torch.FloatTensor(self._dones[idx]).to(device),
        }

    def __len__(self): return self._size

    @property
    def is_ready(self): return self._size >= cfg.agent.learning_starts

# ── EntropyGuard ──────────────────────────────────────────────────────────────

class EntropyGuard:
    """
    Захищає SAC від колапсу entropy (alpha → 0).

    Два тригери для reset:
        1. Alpha < min_alpha протягом `patience` перевірок поспіль
        2. Std останніх 200 дій < std_threshold (policy стала deterministic)

    Після reset: log_alpha → init_log_alpha, alpha optimizer скидається.
    """

    def __init__(
        self,
        min_alpha:      float = 0.02,   # мінімально допустиме alpha
        init_log_alpha: float = -1.0,   # куди скидаємо: exp(-1) ≈ 0.37
        patience:       int   = 20,     # кроків нижче мінімуму → reset
        check_freq:     int   = 500,    # перевірка кожні N train steps
        std_threshold:  float = 0.05,   # мін std дій (нижче = collapsed)
    ):
        self.min_alpha      = min_alpha
        self.init_log_alpha = init_log_alpha
        self.patience       = patience
        self.check_freq     = check_freq
        self.std_threshold  = std_threshold

        self._below_min_count = 0
        self._reset_count     = 0
        self._action_history  = deque(maxlen=200)

    def record_action(self, action: float) -> None:
        self._action_history.append(action)

    def check_and_fix(self, log_alpha: torch.Tensor, step: int) -> tuple[bool, str]:
        """
        Returns (was_reset, reason).
        Викликати після кожного train step.
        """
        if step % self.check_freq != 0:
            return False, ""

        alpha = float(log_alpha.exp().item())

        # Тригер 1: alpha занадто малий тривалий час
        if alpha < self.min_alpha:
            self._below_min_count += 1
            if self._below_min_count >= self.patience:
                self._do_reset(log_alpha, f"alpha={alpha:.5f}")
                return True, f"alpha_collapse"
        else:
            self._below_min_count = 0

        # Тригер 2: дії перестали варіюватись
        if len(self._action_history) >= 100:
            std = float(np.std(list(self._action_history)))
            if std < self.std_threshold:
                self._do_reset(log_alpha, f"action_std={std:.4f}")
                return True, f"deterministic_policy"

        return False, ""

    def _do_reset(self, log_alpha: torch.Tensor, reason: str) -> None:
        with torch.no_grad():
            log_alpha.fill_(self.init_log_alpha)
        self._below_min_count = 0
        self._reset_count    += 1
        log.warning(
            f"⚠️  EntropyGuard RESET #{self._reset_count}: {reason} "
            f"→ alpha={float(np.exp(self.init_log_alpha)):.3f}"
        )

    @property
    def reset_count(self) -> int:
        return self._reset_count


# ── SACConfig ─────────────────────────────────────────────────────────────────

@dataclass
class SACConfig:
    # Learning rates (знижені для стабільності)
    actor_lr:               float = 1e-4    # було 3e-4
    critic_lr:              float = 1e-4
    alpha_lr:               float = 1e-5   # КЛЮЧОВО: × 30 повільніше → alpha стабільний

    # SAC core
    gamma:                  float = 0.99
    tau:                    float = 0.005
    batch_size:             int   = 256
    buffer_size:            int   = 200_000  # було 500k (16.8 GB) → 6.7 GB

    # Networks
    feature_dim:            int   = 128
    hidden_dim:             int   = 256

    # Entropy (виправлено)
    auto_entropy:           bool  = True
    target_entropy:         float = -0.5   # було -1.0 — вимагаємо більше exploration
    init_temperature:       float = 1.0    # було 0.2 — починаємо з exploration

    # Training
    learning_starts:        int   = 10_000
    gradient_steps:         int   = 1

    # EntropyGuard
    use_entropy_guard:      bool  = True
    min_alpha:              float = 0.02
    guard_patience:         int   = 20

    # Mixed Precision
    use_amp:                bool  = True


# ── SAC Agent ─────────────────────────────────────────────────────────────────

class SACAgent:
    """
    Soft Actor-Critic з EntropyGuard.

    Нові механізми проти деградації:
        - EntropyGuard:     авто-reset якщо alpha < min або std < threshold
        - log_alpha clamp:  hard floor після кожного gradient step
        - Alpha optimizer reset після guard reset (очищуємо momentum)
    """

    def __init__(
        self,
        obs_shape:  tuple[int, int],
        action_dim: int = 1,
        device:     str = "cuda",
        sac_cfg:    SACConfig | None = None,
    ):
        self.obs_shape  = obs_shape
        self.action_dim = action_dim
        self.device     = device if torch.cuda.is_available() else "cpu"
        self.cfg        = sac_cfg or SACConfig()

        # ── Мережі ───────────────────────────────────────────
        self.extractor     = CNNGRUExtractor(obs_shape, self.cfg.feature_dim).to(self.device)
        self.actor         = ActorNetwork(self.cfg.feature_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self.critic        = CriticNetwork(self.cfg.feature_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self.critic_target = CriticNetwork(self.cfg.feature_dim, action_dim, self.cfg.hidden_dim).to(self.device)
        self._hard_update(self.critic, self.critic_target)
        self.critic_target.eval()

        # ── Temperature ───────────────────────────────────────
        init_log = float(np.log(max(self.cfg.init_temperature, 1e-8)))
        self.log_alpha     = torch.tensor(init_log, requires_grad=True, device=self.device)
        self.log_alpha_min = torch.tensor(-4.0, device=self.device)   # hard floor ≈ 0.018

        if self.cfg.auto_entropy:
            self.target_entropy = torch.tensor(self.cfg.target_entropy, device=self.device)

        # ── Оптимайзери ──────────────────────────────────────
        actor_params  = list(self.extractor.parameters()) + list(self.actor.parameters())
        critic_params = list(self.extractor.parameters()) + list(self.critic.parameters())
        self.actor_opt  = torch.optim.Adam(actor_params,  lr=self.cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(critic_params, lr=self.cfg.critic_lr)
        if self.cfg.auto_entropy:
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg.alpha_lr)

        # ── Scaler ────────────────────────────────────────────
        self.scaler = GradScaler("cuda", enabled=self.cfg.use_amp and self.device == "cuda")

        # ── Replay Buffer ─────────────────────────────────────
        self.replay_buffer = ReplayBuffer(
            capacity=self.cfg.buffer_size,
            obs_shape=obs_shape,
            action_dim=action_dim,
        )

        # ── EntropyGuard ──────────────────────────────────────
        self.entropy_guard = (
            EntropyGuard(
                min_alpha=self.cfg.min_alpha,
                patience=self.cfg.guard_patience,
            )
            if self.cfg.use_entropy_guard else None
        )

        # ── EpsilonGreedy — ВИДАЛЕНО ─────────────────────────
        # SAC має вбудований exploration через entropy maximization.
        # ε-greedy надлишковий і забруднює replay buffer random transitions.
        # Замість нього використовуємо EntropyGuard + log_alpha floor.
        self.epsilon_greedy = None

        # ── Tracking ──────────────────────────────────────────
        self._total_steps   = 0
        self._train_steps   = 0
        self._episode_count = 0
        self._metrics       = deque(maxlen=1000)

        n_params = sum(
            p.numel() for net in [self.extractor, self.actor, self.critic]
            for p in net.parameters()
        )
        log.info(
            f"SACAgent | device: {self.device} | params: {n_params:,} | "
            f"AMP: {self.cfg.use_amp} | EntropyGuard: {self.cfg.use_entropy_guard} | "
            f"init_alpha: {self.cfg.init_temperature:.2f} | target_H: {self.cfg.target_entropy}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Action selection
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        Вибирає дію з двома режимами:

        Training (deterministic=False):
            - Warm-up (buffer < 10k): random uniform — заповнюємо buffer різноманітним досвідом
            - Після warm-up: SAC stochastic policy — α регулює ступінь exploration

        Inference (deterministic=True):
            - SAC mean action — для eval, backtest, live trading
        """
        if not deterministic and not self.replay_buffer.is_ready:
            # Warm-up: buffer ще порожній — чистий random
            action = np.random.uniform(0, 1, self.action_dim).astype(np.float32)
        else:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
                features  = self.extractor(obs_t)
                action, _ = self.actor(features, deterministic=deterministic)
            action = action.squeeze(0).cpu().numpy().astype(np.float32)

        # EntropyGuard моніторить std дій → детектує якщо policy стала deterministic
        if self.entropy_guard:
            self.entropy_guard.record_action(float(action[0]))

        return action

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────

    def train_step(self) -> dict[str, float] | None:
        if not self.replay_buffer.is_ready:
            return None

        batch = self.replay_buffer.sample(self.cfg.batch_size, self.device)

        # ── Critic update ─────────────────────────────────────
        # Окремий forward pass для critic
        with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
            features_c      = self.extractor(batch["obs"])
            next_features_c = self.extractor(batch["next_obs"])
        critic_loss, critic_info = self._update_critic(features_c, next_features_c, batch)

        # ── Actor update ──────────────────────────────────────
        # КЛЮЧОВО: окремий forward pass — features_c вже зруйновані після critic.backward()
        with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
            features_a = self.extractor(batch["obs"])
        actor_loss, actor_info = self._update_actor(features_a)

        # ── Temperature update ────────────────────────────────
        alpha_loss = 0.0
        if self.cfg.auto_entropy:
            with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
                features_t = self.extractor(batch["obs"])
            alpha_loss = self._update_temperature(features_t)

        self._soft_update(self.critic, self.critic_target, self.cfg.tau)
        self._train_steps += 1

        # ── EntropyGuard ──────────────────────────────────────
        if self.entropy_guard:
            was_reset, _ = self.entropy_guard.check_and_fix(
                self.log_alpha, self._train_steps
            )
            if was_reset:
                self.alpha_opt = torch.optim.Adam(
                    [self.log_alpha], lr=self.cfg.alpha_lr
                )

        metrics = {
            "critic_loss":   critic_loss,
            "actor_loss":    actor_loss,
            "alpha_loss":    alpha_loss,
            "alpha":         self.alpha,
            "q1_mean":       critic_info["q1_mean"],
            "q2_mean":       critic_info["q2_mean"],
            "log_prob":      actor_info["log_prob"],
            "guard_resets":  float(self.entropy_guard.reset_count if self.entropy_guard else 0),
        }
        self._metrics.append(metrics)
        return metrics

    def _update_critic(self, features, next_features, batch):
        with torch.no_grad():
            with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
                next_actions, next_log_probs = self.actor(next_features)
                q1_next, q2_next = self.critic_target(next_features, next_actions)
                q_next   = torch.min(q1_next, q2_next)
                alpha    = self.log_alpha.exp()
                q_target = (
                    batch["rewards"] +
                    (1.0 - batch["dones"]) * self.cfg.gamma *
                    (q_next - alpha * next_log_probs)
                )

        self.critic_opt.zero_grad()
        with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
            q1, q2 = self.critic(features, batch["actions"])
            loss   = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.critic_opt)
        nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + list(self.extractor.parameters()),
            max_norm=1.0,
        )
        self.scaler.step(self.critic_opt)
        self.scaler.update()
        return loss.item(), {"q1_mean": q1.mean().item(), "q2_mean": q2.mean().item()}

    def _update_actor(self, features):
        for p in self.critic.parameters():
            p.requires_grad_(False)

        self.actor_opt.zero_grad()
        with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
            actions, log_probs = self.actor(features)
            q1, q2  = self.critic(features, actions)
            q_min   = torch.min(q1, q2)
            alpha   = self.log_alpha.exp()
            loss    = (alpha * log_probs - q_min).mean()

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.actor_opt)
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.extractor.parameters()),
            max_norm=1.0,
        )
        self.scaler.step(self.actor_opt)
        self.scaler.update()

        for p in self.critic.parameters():
            p.requires_grad_(True)

        return loss.item(), {"log_prob": log_probs.mean().item()}

    def _update_temperature(self, features: torch.Tensor) -> float:
        with torch.no_grad():
            with autocast("cuda", enabled=self.cfg.use_amp and self.device == "cuda"):
                _, log_probs = self.actor(features)

        self.alpha_opt.zero_grad()
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            self.log_alpha.clamp_(min=self.log_alpha_min)

        return alpha_loss.item()

    # ─────────────────────────────────────────────────────────────────────────
    # Target network
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _soft_update(source, target, tau):
        with torch.no_grad():
            for s, t in zip(source.parameters(), target.parameters()):
                t.data.mul_(1.0 - tau).add_(tau * s.data)

    @staticmethod
    def _hard_update(source, target):
        target.load_state_dict(source.state_dict())

    # ─────────────────────────────────────────────────────────────────────────
    # Save / Load
    # ─────────────────────────────────────────────────────────────────────────

    def save(self, path, tag="latest"):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        filepath = path / f"sac_{tag}.pt"
        ckpt = {
            "extractor":     self.extractor.state_dict(),
            "actor":         self.actor.state_dict(),
            "critic":        self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha":     self.log_alpha.item(),
            "actor_opt":     self.actor_opt.state_dict(),
            "critic_opt":    self.critic_opt.state_dict(),
            "total_steps":   self._total_steps,
            "train_steps":   self._train_steps,
            "obs_shape":     self.obs_shape,
            "action_dim":    self.action_dim,
            "sac_cfg":       self.cfg,
        }
        if self.cfg.auto_entropy:
            ckpt["alpha_opt"] = self.alpha_opt.state_dict()
        torch.save(ckpt, filepath)
        log.info(f"💾 Checkpoint: {filepath}")
        return filepath

    def load(self, path, tag="latest"):
        filepath = Path(path) / f"sac_{tag}.pt"
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint не знайдено: {filepath}")
        ckpt = torch.load(filepath, map_location=self.device, weights_only=False)
        self.extractor.load_state_dict(ckpt["extractor"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.fill_(ckpt["log_alpha"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        if self.cfg.auto_entropy and "alpha_opt" in ckpt:
            self.alpha_opt.load_state_dict(ckpt["alpha_opt"])
        self._total_steps = ckpt.get("total_steps", 0)
        self._train_steps = ckpt.get("train_steps", 0)
        log.info(f"✅ Завантажено: {filepath} | steps={self._total_steps:,}")

    def load_actor_only(self, path, tag="best"):
        filepath = Path(path) / f"sac_{tag}.pt"
        ckpt = torch.load(filepath, map_location=self.device, weights_only=False)
        self.extractor.load_state_dict(ckpt["extractor"])
        self.actor.load_state_dict(ckpt["actor"])
        self.extractor.eval()
        self.actor.eval()
        log.info(f"✅ Actor завантажено: {filepath}")

    def set_training_mode(self, training=True):
        self.extractor.train(training)
        self.actor.train(training)
        self.critic.train(training)

    def get_metrics_summary(self, last_n=100):
        if not self._metrics:
            return {}
        recent = list(self._metrics)[-last_n:]
        return {k: np.mean([m[k] for m in recent]) for k in recent[0].keys()}

    @property
    def alpha(self): return float(self.log_alpha.exp().item())

    @property
    def buffer_size(self): return len(self.replay_buffer)

    @property
    def is_ready(self): return self.replay_buffer.is_ready