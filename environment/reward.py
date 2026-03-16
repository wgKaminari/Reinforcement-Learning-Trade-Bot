"""
environment/reward.py  — ОНОВЛЕНА ВЕРСІЯ
-----------------------------------------
Два ключових покращення:

1. Differential Sharpe Reward (замість log_return)
   - Оновлює online статистику (μ, σ) кожен крок
   - Reward = gradient of Sharpe by return
   - Агент вчиться максимізувати risk-adjusted return,
     а не просто return → менше constant-hold behavior

2. Diversity Bonus
   - Маленький бонус коли агент змінює позицію значимо
   - Маленький штраф коли позиція "застрягла" надовго
   - Запобігає константній 80% позиції
"""

from __future__ import annotations

from collections import deque
import numpy as np


class RewardCalculator:
    """
    Обчислює reward на кожному кроці.

    Режими:
        log_return:  простий baseline
        sharpe:      rolling Sharpe ratio
        combined:    log_return + sharpe + penalties (старий)
        diff_sharpe: Differential Sharpe (рекомендований — новий)
    """

    def __init__(
        self,
        reward_type:          str   = "diff_sharpe",
        commission_rate:      float = 0.001,
        slippage:             float = 0.0005,
        sharpe_window:        int   = 30,
        drawdown_penalty:     float = 0.5,
        max_drawdown_pct:     float = 0.15,
        transaction_penalty:  float = 0.003,   # підвищено з 0.001
        holding_bonus:        float = 0.0001,
        # Differential Sharpe параметри
        diff_sharpe_eta:      float = 0.01,    # learning rate для online stats
        # Diversity параметри
        diversity_bonus:      float = 0.0003,  # за значиму зміну позиції
        stuck_penalty:        float = 0.0002,  # за застрягання на одній позиції
        stuck_threshold:      int   = 50,      # кроків без зміни → penalty
    ):
        self.reward_type         = reward_type
        self.commission_rate     = commission_rate
        self.slippage            = slippage
        self.sharpe_window       = sharpe_window
        self.drawdown_penalty    = drawdown_penalty
        self.max_drawdown_pct    = max_drawdown_pct
        self.transaction_penalty = transaction_penalty
        self.holding_bonus       = holding_bonus
        self.diff_sharpe_eta     = diff_sharpe_eta
        self.diversity_bonus     = diversity_bonus
        self.stuck_penalty       = stuck_penalty
        self.stuck_threshold     = stuck_threshold

        self._reset()

    def reset(self) -> None:
        self._reset()

    def _reset(self) -> None:
        # Загальний стан
        self._returns_history = deque(maxlen=self.sharpe_window)
        self._peak_value      = 1.0

        # Differential Sharpe — online estimates
        self._A = 0.0   # running mean of returns
        self._B = 0.0   # running mean of squared returns

        # Diversity tracking
        self._steps_since_change = 0
        self._last_position      = None

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def calculate(
        self,
        prev_portfolio_value: float,
        curr_portfolio_value: float,
        position_before:      float,
        position_after:       float,
        done:                 bool = False,
    ) -> tuple[float, dict]:

        if self.reward_type == "diff_sharpe":
            reward, info = self._diff_sharpe_reward(
                prev_portfolio_value, curr_portfolio_value,
                position_before, position_after
            )
        elif self.reward_type == "log_return":
            reward, info = self._log_return_reward(
                prev_portfolio_value, curr_portfolio_value,
                position_before, position_after
            )
        elif self.reward_type == "combined":
            reward, info = self._combined_reward(
                prev_portfolio_value, curr_portfolio_value,
                position_before, position_after
            )
        else:
            raise ValueError(f"Невідомий тип reward: {self.reward_type}")

        # Diversity bonus/penalty — однаковий для всіх режимів
        div_bonus, div_info = self._diversity_component(position_before, position_after)
        reward += div_bonus
        info.update(div_info)

        self._peak_value = max(self._peak_value, curr_portfolio_value)
        return reward, info

    # ─────────────────────────────────────────────────────────────────────────
    # Differential Sharpe Reward
    # ─────────────────────────────────────────────────────────────────────────

    def _diff_sharpe_reward(
        self,
        prev_val:   float,
        curr_val:   float,
        pos_before: float,
        pos_after:  float,
    ) -> tuple[float, dict]:
        """
        Differential Sharpe Ratio (Moody & Saffell, 1998).

        Ідея: замість reward = return, reward = gradient of Sharpe by return.
        Агент вчиться робити дії що покращують Sharpe, а не просто return.
        Це природно запобігає buy-and-hold оскільки постійна позиція
        не покращує Sharpe у боковому/ведмежому ринку.

        Online update:
            A_t = A_{t-1} + η (R_t - A_{t-1})     # running mean
            B_t = B_{t-1} + η (R_t² - B_{t-1})    # running mean of squares
            DSR = (B_{t-1}·ΔR_t - 0.5·A_{t-1}·ΔR_t²) / (B_{t-1} - A_{t-1}²)^1.5
        """
        # Чистий return цього кроку (мінус costs)
        raw_ret = np.log(curr_val / (prev_val + 1e-10))
        costs   = self._transaction_cost(pos_before, pos_after, prev_val)
        R_t     = raw_ret - costs

        # Оновлюємо online stats
        delta_A = R_t - self._A
        delta_B = R_t ** 2 - self._B
        A_prev, B_prev = self._A, self._B

        self._A += self.diff_sharpe_eta * delta_A
        self._B += self.diff_sharpe_eta * delta_B

        # Differential Sharpe
        denom = (B_prev - A_prev ** 2)
        if denom > 1e-10:
            dsr = (B_prev * delta_A - 0.5 * A_prev * delta_B) / (denom ** 1.5)
            dsr = np.clip(dsr, -10.0, 10.0)   # clip для стабільності
        else:
            dsr = R_t  # fallback для перших кроків

        # Drawdown penalty
        current_dd = (self._peak_value - curr_val) / (self._peak_value + 1e-10)
        dd_penalty = 0.0
        if current_dd > 0.05:
            dd_penalty = self.drawdown_penalty * (current_dd - 0.05)

        reward = dsr * 0.1 - dd_penalty   # scale DSR до розумних значень

        info = {
            "raw_return":   raw_ret,
            "costs":        costs,
            "dsr":          dsr,
            "dd_penalty":   dd_penalty,
            "running_mean": self._A,
            "running_std":  float(np.sqrt(max(self._B - self._A**2, 0))),
        }
        return float(reward), info

    # ─────────────────────────────────────────────────────────────────────────
    # Diversity bonus
    # ─────────────────────────────────────────────────────────────────────────

    def _diversity_component(
        self,
        pos_before: float,
        pos_after:  float,
    ) -> tuple[float, dict]:
        """
        Два компоненти:
        1. Bonus якщо агент зробив значиму зміну позиції (> 10%)
        2. Penalty якщо позиція не змінювалась > stuck_threshold кроків
        """
        delta   = abs(pos_after - pos_before)
        bonus   = 0.0
        penalty = 0.0

        # Трекаємо незмінність позиції
        if self._last_position is not None and abs(pos_after - self._last_position) < 0.02:
            self._steps_since_change += 1
        else:
            self._steps_since_change = 0

        self._last_position = pos_after

        # Бонус за зміну позиції
        if delta > 0.10:
            bonus = self.diversity_bonus

        # Штраф за застрягання
        if self._steps_since_change > self.stuck_threshold:
            penalty = self.stuck_penalty

        return bonus - penalty, {
            "diversity_bonus":   bonus,
            "stuck_penalty":     penalty,
            "steps_no_change":   self._steps_since_change,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Старі reward функції (залишаємо для порівняння)
    # ─────────────────────────────────────────────────────────────────────────

    def _log_return_reward(self, prev_val, curr_val, pos_before, pos_after):
        pnl   = np.log(curr_val / (prev_val + 1e-10))
        costs = self._transaction_cost(pos_before, pos_after, prev_val)
        return float(pnl - costs), {"pnl": pnl, "costs": costs}

    def _combined_reward(self, prev_val, curr_val, pos_before, pos_after):
        pnl   = np.log(curr_val / (prev_val + 1e-10))
        costs = self._transaction_cost(pos_before, pos_after, prev_val)
        step_r = pnl - costs
        self._returns_history.append(step_r)

        sharpe_bonus = 0.0
        if len(self._returns_history) >= 10:
            rets         = np.array(self._returns_history)
            rolling_s    = np.mean(rets) / (np.std(rets) + 1e-10)
            sharpe_bonus = max(0.0, rolling_s) * 0.05

        current_dd = (self._peak_value - curr_val) / (self._peak_value + 1e-10)
        dd_penalty = max(0.0, current_dd - 0.05) * self.drawdown_penalty

        position_changed = abs(pos_after - pos_before) > 0.01
        hold_bonus = 0.0 if position_changed else self.holding_bonus

        reward = pnl + sharpe_bonus - costs - dd_penalty + hold_bonus
        return float(reward), {
            "pnl": pnl, "sharpe_bonus": sharpe_bonus,
            "costs": costs, "dd_penalty": dd_penalty,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Transaction cost model
    # ─────────────────────────────────────────────────────────────────────────

    def _transaction_cost(self, pos_before, pos_after, portfolio_value):
        delta = abs(pos_after - pos_before)
        if delta < 0.001:
            return 0.0
        trade_value = delta * portfolio_value
        commission  = trade_value * self.commission_rate
        slippage    = trade_value * self.slippage
        return (commission + slippage) / portfolio_value

    # ─────────────────────────────────────────────────────────────────────────
    # Properties
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def recent_sharpe(self) -> float:
        if len(self._returns_history) < 5:
            return 0.0
        rets = np.array(self._returns_history)
        return float(np.mean(rets) / (np.std(rets) + 1e-10) * np.sqrt(8760))

    @property
    def running_sharpe(self) -> float:
        """Differential Sharpe поточний."""
        denom = self._B - self._A ** 2
        if denom <= 0:
            return 0.0
        return float(self._A / (np.sqrt(denom) + 1e-10))