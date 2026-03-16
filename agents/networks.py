"""
agents/networks.py
------------------
Нейронні мережі для SAC агента.

Архітектура Feature Extractor:
    Input (batch, lookback, features)
        ↓
    Conv1D Block  → ловить локальні патерни свічок
        ↓
    GRU Layer     → ловить довгострокові залежності
        ↓
    Attention     → важить важливі часові кроки
        ↓
    Linear + Norm → компактне представлення [batch, 128]

Потім:
    Actor:  feature_vec → mean, log_std → action (reparameterization)
    Critic: (feature_vec + action) → Q-value  (twin critics)
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger

log = get_logger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def init_weights(module: nn.Module, gain: float = 1.0) -> None:
    """Orthogonal initialization — стандарт для RL мереж."""
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRU):
        for name, param in module.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)


# ── Self-Attention ────────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """
    Scaled Dot-Product Self-Attention по часовій осі.
    Дозволяє мережі фокусуватись на важливих часових кроках.

    Input:  (batch, seq_len, d_model)
    Output: (batch, d_model)  ← weighted sum по seq_len
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model  = d_model
        self.n_heads  = n_heads
        self.d_head   = d_model // n_heads
        self.scale    = math.sqrt(self.d_head)

        self.q_proj   = nn.Linear(d_model, d_model, bias=False)
        self.k_proj   = nn.Linear(d_model, d_model, bias=False)
        self.v_proj   = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout  = nn.Dropout(dropout)
        self.norm     = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, d_model) — контекстний вектор
        """
        B, T, D = x.shape

        # Multi-head projections
        def reshape(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q = reshape(self.q_proj(x))   # (B, heads, T, d_head)
        K = reshape(self.k_proj(x))
        V = reshape(self.v_proj(x))

        # Attention scores
        scores  = torch.matmul(Q, K.transpose(-2, -1)) / self.scale   # (B, heads, T, T)
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # Weighted aggregation
        context = torch.matmul(weights, V)                             # (B, heads, T, d_head)
        context = context.transpose(1, 2).contiguous().view(B, T, D)  # (B, T, D)
        context = self.out_proj(context)

        # Residual + LayerNorm
        out = self.norm(x + context)   # (B, T, D)

        # Агрегуємо по часу: беремо останній крок (найактуальніший)
        return out[:, -1, :]           # (B, D)


# ── CNN Block ─────────────────────────────────────────────────────────────────

class CNNBlock(nn.Module):
    """
    1D Convolutional block для виявлення локальних патернів свічок.
    2 шари Conv1D з residual connection.

    Input:  (batch, seq_len, in_channels)
    Output: (batch, seq_len, out_channels)
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int = 3,
        dropout:      float = 0.1,
    ):
        super().__init__()
        pad = kernel_size // 2   # same padding

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=pad)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.GELU()

        # Projection для residual якщо розміри різні
        self.residual_proj = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, channels) — PyTorch-style: потребує transpose
        """
        # Conv1d очікує (batch, channels, seq_len)
        x_t    = x.transpose(1, 2)
        res    = self.residual_proj(x_t)

        out    = self.act(self.norm1(self.conv1(x_t)))
        out    = self.drop(out)
        out    = self.act(self.norm2(self.conv2(out)))
        out    = out + res                          # residual

        return out.transpose(1, 2)                 # назад до (batch, seq_len, channels)


# ── Feature Extractor ─────────────────────────────────────────────────────────

class CNNGRUExtractor(nn.Module):
    """
    ⭐ Основний Feature Extractor для Trading Bot.

    Pipeline:
        Input (B, T, F)
          → CNN Block (локальні патерни)
          → GRU (temporal dependencies)
          → Attention (фокус на важливі кроки)
          → Linear (стискаємо до feature_dim)
          → Output (B, feature_dim)

    Args:
        obs_shape:    (lookback, n_features) — розмір одного observation
        feature_dim:  Розмір вихідного вектору (128 або 256)
        cnn_channels: Кількість каналів CNN
        gru_hidden:   Розмір прихованого стану GRU
        gru_layers:   Кількість шарів GRU
        n_heads:      Кількість голів Attention
        dropout:      Dropout rate
    """

    def __init__(
        self,
        obs_shape:    tuple[int, int],
        feature_dim:  int   = 128,
        cnn_channels: int   = 64,
        gru_hidden:   int   = 256,
        gru_layers:   int   = 2,
        n_heads:      int   = 4,
        dropout:      float = 0.1,
    ):
        super().__init__()
        seq_len, n_features = obs_shape

        # ── CNN Block ─────────────────────────────────────────
        self.cnn = CNNBlock(
            in_channels=n_features,
            out_channels=cnn_channels,
            kernel_size=3,
            dropout=dropout,
        )

        # ── GRU ───────────────────────────────────────────────
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=False,   # causal: не дивимось у майбутнє
        )

        # ── Attention ─────────────────────────────────────────
        self.attention = TemporalAttention(
            d_model=gru_hidden,
            n_heads=n_heads,
            dropout=dropout,
        )

        # ── Output projection ─────────────────────────────────
        self.output_proj = nn.Sequential(
            nn.Linear(gru_hidden, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

        self.feature_dim = feature_dim

        # Ініціалізація ваг
        self.apply(init_weights)

        n_params = sum(p.numel() for p in self.parameters())
        log.info(f"CNNGRUExtractor | params: {n_params:,} | output_dim: {feature_dim}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch, lookback, n_features) — observation tensor
        Returns:
            (batch, feature_dim) — compact feature vector
        """
        # CNN: ловить локальні патерни (дожі, молот, поглинання...)
        x = self.cnn(obs)                          # (B, T, cnn_channels)

        # GRU: ловить тренди та послідовності
        x, _ = self.gru(x)                         # (B, T, gru_hidden)

        # Attention: фокусується на найважливіших кроках
        x = self.attention(x)                      # (B, gru_hidden)

        # Проекція у feature_dim
        x = self.output_proj(x)                    # (B, feature_dim)

        return x


# ── Actor Network ─────────────────────────────────────────────────────────────

class ActorNetwork(nn.Module):
    """
    SAC Actor: видає розподіл дій (Gaussian policy).
    action = tanh(mean + std * noise)  — reparameterization trick

    Output: дія ∈ [0, 1] (Spot trading: % капіталу в BTC)
    """

    LOG_STD_MIN = -20
    LOG_STD_MAX =  2

    def __init__(
        self,
        feature_dim: int,
        action_dim:  int = 1,
        hidden_dim:  int = 256,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.mean_head    = nn.Linear(hidden_dim // 2, action_dim)
        self.log_std_head = nn.Linear(hidden_dim // 2, action_dim)

        self.apply(init_weights)
        # Менший gain для output шарів
        init_weights(self.mean_head,    gain=0.01)
        init_weights(self.log_std_head, gain=0.01)

    def forward(
        self,
        features: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features:      (batch, feature_dim)
            deterministic: True = використовуємо mean (inference mode)

        Returns:
            (action, log_prob)
            action:   (batch, action_dim) ∈ [0, 1]
            log_prob: (batch, 1) — log probability дії
        """
        x       = self.net(features)
        mean    = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std     = log_std.exp()

        if deterministic:
            # Inference: беремо mean без шуму
            raw_action = mean
        else:
            # Training: sample з Gaussian (reparameterization)
            noise      = torch.randn_like(mean)
            raw_action = mean + std * noise

        # Squash через Sigmoid: [−∞, ∞] → [0, 1]
        # (Sigmoid замість Tanh бо нам потрібно [0,1], не [-1,1])
        action   = torch.sigmoid(raw_action)

        # Log probability (враховуємо Jacobian від sigmoid squashing)
        # log π(a|s) = log N(z) - log |d(sigmoid)/dz|
        # log |d(sigmoid)/dz| = log(sigmoid(z)) + log(1 - sigmoid(z)) = log(a) + log(1-a)
        log_prob = (
            -0.5 * ((raw_action - mean) / (std + 1e-8)).pow(2)
            - log_std
            - math.log(math.sqrt(2 * math.pi))
        )
        # Jacobian correction for sigmoid squashing
        log_prob -= torch.log(action * (1 - action) + 1e-6)
        log_prob  = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def get_action(self, features: torch.Tensor) -> torch.Tensor:
        """Deterministic action для inference."""
        action, _ = self.forward(features, deterministic=True)
        return action


# ── Critic Network ────────────────────────────────────────────────────────────

class CriticNetwork(nn.Module):
    """
    SAC Twin Critic: два Q-networks для зменшення overestimation bias.
    Q(s, a) → scalar value

    Twin critics: під час update беремо min(Q1, Q2) — conservative estimate.
    """

    def __init__(
        self,
        feature_dim: int,
        action_dim:  int = 1,
        hidden_dim:  int = 256,
    ):
        super().__init__()

        input_dim = feature_dim + action_dim

        def make_q() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

        self.apply(init_weights)
        # Output шар: менший gain
        init_weights(self.q1[-1], gain=1.0)
        init_weights(self.q2[-1], gain=1.0)

    def forward(
        self,
        features: torch.Tensor,
        action:   torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: (batch, feature_dim)
            action:   (batch, action_dim)
        Returns:
            (q1_value, q2_value) — кожен (batch, 1)
        """
        x  = torch.cat([features, action], dim=-1)
        q1 = self.q1(x)
        q2 = self.q2(x)
        return q1, q2

    def q_min(
        self,
        features: torch.Tensor,
        action:   torch.Tensor,
    ) -> torch.Tensor:
        """Повертає min(Q1, Q2) — conservative Q-value."""
        q1, q2 = self.forward(features, action)
        return torch.min(q1, q2)


# ── Full Policy (Extractor + Actor + Critic) ──────────────────────────────────

class TradingPolicy(nn.Module):
    """
    Обгортка що об'єднує всі компоненти в одну мережу.
    Зручно для збереження/завантаження та підрахунку параметрів.
    """

    def __init__(self, obs_shape: tuple[int, int], action_dim: int = 1):
        super().__init__()

        self.extractor = CNNGRUExtractor(obs_shape)
        self.actor     = ActorNetwork(self.extractor.feature_dim, action_dim)
        self.critic    = CriticNetwork(self.extractor.feature_dim, action_dim)

        total_params = sum(p.numel() for p in self.parameters())
        log.info(f"TradingPolicy | total params: {total_params:,}")

    def extract(self, obs: torch.Tensor) -> torch.Tensor:
        return self.extractor(obs)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        features = self.extractor(obs)
        return self.actor(features, deterministic=deterministic)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        features = self.extractor(obs)
        return self.critic(features, action)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time
    from utils.gpu_check import setup_optimal_gpu_settings

    print("=== Neural Networks Test ===\n")
    device = setup_optimal_gpu_settings()

    # Параметри
    batch_size  = 64
    lookback    = 60
    n_features  = 50
    obs_shape   = (lookback, n_features)

    # Synthetic batch
    obs    = torch.randn(batch_size, lookback, n_features).to(device)
    action = torch.rand(batch_size, 1).to(device)

    # ── Feature Extractor ─────────────────────────────────────
    print("1. CNNGRUExtractor:")
    extractor = CNNGRUExtractor(obs_shape).to(device)
    t0 = time.perf_counter()
    with autocast("cuda"):
        features = extractor(obs)
    t1 = time.perf_counter()
    print(f"   Input:   {obs.shape}")
    print(f"   Output:  {features.shape}")
    print(f"   Forward: {(t1-t0)*1000:.1f} ms")
    print(f"   Params:  {sum(p.numel() for p in extractor.parameters()):,}")

    # ── Actor ────────────────────────────────────────────────
    print("\n2. ActorNetwork:")
    actor = ActorNetwork(feature_dim=128).to(device)
    with autocast("cuda"):
        act, log_prob = actor(features)
    print(f"   Action:   {act.shape}  range=[{act.min():.3f}, {act.max():.3f}]")
    print(f"   Log prob: {log_prob.shape}")
    print(f"   Params:   {sum(p.numel() for p in actor.parameters()):,}")

    # ── Critic ────────────────────────────────────────────────
    print("\n3. CriticNetwork (Twin):")
    critic = CriticNetwork(feature_dim=128).to(device)
    with autocast("cuda"):
        q1, q2 = critic(features, act)
    print(f"   Q1: {q1.shape}  Q2: {q2.shape}")
    print(f"   Params: {sum(p.numel() for p in critic.parameters()):,}")

    # ── Full Policy ───────────────────────────────────────────
    print("\n4. TradingPolicy (full):")
    policy = TradingPolicy(obs_shape).to(device)
    with autocast("cuda"):
        act2, lp2 = policy.act(obs)
        q1_2, q2_2 = policy.evaluate(obs, act2)
    total = sum(p.numel() for p in policy.parameters())
    print(f"   Total params:  {total:,}")

    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1024 / 1024
        print(f"   VRAM used:     {mem:.1f} MB  (з {4096} MB доступних)")

    # ── Gradient flow test ────────────────────────────────────
    print("\n5. Gradient flow:")
    loss = (q1_2.mean() + q2_2.mean()) * 0.5
    loss.backward()
    has_grad = all(p.grad is not None for p in policy.parameters() if p.requires_grad)
    print(f"   Gradients OK: {has_grad}")

    print("\n✅ Networks готові!")