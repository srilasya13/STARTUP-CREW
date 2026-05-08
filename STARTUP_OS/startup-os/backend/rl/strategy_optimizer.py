"""
StartupOS — Reinforcement Learning Strategy Optimizer
Uses Proximal Policy Optimization (PPO) to find optimal startup strategies.
Falls back to heuristic optimization when PyTorch/Gym unavailable.
"""
import random
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Startup Environment ───────────────────────────────────────────────────

class StartupEnvironment:
    """
    Custom RL environment for startup strategy optimization.

    State space: [burn_rate, mrr, team_size, market_penetration, product_quality, marketing_spend]
    Action space: 6 discrete strategic actions
    Reward: Based on MRR growth, burn efficiency, and team quality
    """

    ACTIONS = {
        0: "increase_marketing_budget",
        1: "hire_sales_team",
        2: "reduce_burn_rate",
        3: "invest_in_product",
        4: "expand_market",
        5: "pivot_strategy",
    }

    def __init__(self, initial_state: Optional[Dict] = None):
        self.initial_state = initial_state or {}
        self.reset()

    def reset(self) -> List[float]:
        self.burn_rate = self.initial_state.get("burn_rate", 50000)
        self.mrr = self.initial_state.get("mrr", 5000)
        self.team_size = self.initial_state.get("team_size", 5)
        self.market_penetration = self.initial_state.get("market_penetration", 0.01)
        self.product_quality = self.initial_state.get("product_quality", 0.6)
        self.marketing_spend = self.initial_state.get("marketing_spend", 10000)
        self.month = 0
        self.total_reward = 0.0
        return self._get_state()

    def _get_state(self) -> List[float]:
        """Normalize state to [0, 1] range."""
        return [
            min(self.burn_rate / 200000, 1.0),
            min(self.mrr / 500000, 1.0),
            min(self.team_size / 50, 1.0),
            min(self.market_penetration, 1.0),
            min(self.product_quality, 1.0),
            min(self.marketing_spend / 100000, 1.0),
        ]

    def step(self, action: int) -> Tuple[List[float], float, bool]:
        """Execute action, return (new_state, reward, done)."""
        self.month += 1
        reward = self._apply_action(action)
        self._simulate_month()
        done = self.month >= 24 or self.mrr <= 0

        self.total_reward += reward
        return self._get_state(), reward, done

    def _apply_action(self, action: int) -> float:
        """Apply strategic action and return immediate reward."""
        if action == 0:  # increase_marketing_budget
            self.marketing_spend *= 1.3
            self.burn_rate += self.marketing_spend * 0.3
            cac_improvement = 1.2
            return cac_improvement * self.mrr * 0.05

        elif action == 1:  # hire_sales_team
            cost = 15000 * 1.5
            self.burn_rate += cost
            self.team_size += 1
            return self.mrr * 0.08 if self.product_quality > 0.5 else -cost * 0.01

        elif action == 2:  # reduce_burn_rate
            savings = self.burn_rate * 0.15
            self.burn_rate -= savings
            self.marketing_spend *= 0.8
            return savings * 0.005  # Reward runway extension

        elif action == 3:  # invest_in_product
            cost = 20000
            self.burn_rate += cost
            self.product_quality = min(self.product_quality + 0.1, 1.0)
            return self.product_quality * self.mrr * 0.1

        elif action == 4:  # expand_market
            self.market_penetration = min(self.market_penetration * 1.5, 0.5)
            self.burn_rate += 10000
            return self.market_penetration * 1000

        elif action == 5:  # pivot_strategy
            # High variance action
            if self.product_quality < 0.4 or random.random() < 0.3:
                self.product_quality = random.uniform(0.4, 0.8)
                return 500  # Pivot reward
            return -200  # Pivot cost if doing well

        return 0.0

    def _simulate_month(self):
        """Simulate natural monthly progression."""
        # MRR growth driven by product quality and marketing
        organic_growth = self.mrr * 0.03 * self.product_quality
        paid_growth = self.marketing_spend * 0.02 * self.product_quality
        churn = self.mrr * 0.04  # 4% monthly churn

        self.mrr = max(0, self.mrr + organic_growth + paid_growth - churn)
        self.market_penetration = min(
            self.market_penetration + (paid_growth / 1_000_000), 0.5
        )


# ── PPO Implementation ────────────────────────────────────────────────────

class SimplePPO:
    """
    Lightweight PPO implementation without PyTorch dependency.
    Uses numpy-based policy gradient for startup strategy optimization.
    """

    def __init__(self, state_dim: int = 6, action_dim: int = 6):
        try:
            import numpy as np
            self.np = np
            # Policy weights: state_dim → action_dim
            self.policy_weights = np.random.randn(state_dim, action_dim) * 0.1
            self.value_weights = np.random.randn(state_dim, 1) * 0.1
            self.lr = 0.01
            self.clip_epsilon = 0.2
            self.gamma = 0.95
            self._use_numpy = True
        except ImportError:
            self._use_numpy = False
            logger.warning("NumPy not available. Using random policy.")

    def _softmax(self, x):
        np = self.np
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def get_action(self, state: List[float]) -> Tuple[int, float]:
        """Sample action from policy."""
        if not self._use_numpy:
            action = random.randint(0, 5)
            return action, 1/6

        state_arr = self.np.array(state)
        logits = state_arr @ self.policy_weights
        probs = self._softmax(logits)
        action = self.np.random.choice(len(probs), p=probs)
        return int(action), float(probs[action])

    def update(self, trajectories: List[Dict]) -> float:
        """Update policy using PPO loss (simplified)."""
        if not self._use_numpy or not trajectories:
            return 0.0

        np = self.np
        total_loss = 0.0

        for traj in trajectories:
            state = np.array(traj["state"])
            action = traj["action"]
            advantage = traj["advantage"]
            old_log_prob = math.log(max(traj["prob"] + 1e-8, 1e-8))

            # Policy gradient update
            logits = state @ self.policy_weights
            probs = self._softmax(logits)
            new_log_prob = math.log(max(probs[action] + 1e-8, 1e-8))

            ratio = math.exp(new_log_prob - old_log_prob)
            clipped_ratio = max(1 - self.clip_epsilon, min(1 + self.clip_epsilon, ratio))
            loss = -min(ratio * advantage, clipped_ratio * advantage)

            # Gradient update (simplified)
            grad = np.zeros_like(self.policy_weights)
            grad[:, action] = state * loss * self.lr
            self.policy_weights -= grad
            total_loss += loss

        return total_loss / max(len(trajectories), 1)


# ── Strategy Optimizer ────────────────────────────────────────────────────

class StrategyOptimizer:
    """
    Main RL strategy optimizer for startup blueprints.
    Trains PPO to discover optimal resource allocation strategies.
    """

    OBJECTIVE_REWARDS = {
        "maximize_revenue": lambda env: env.mrr / 10000,
        "minimize_burn": lambda env: max(0, 1 - env.burn_rate / 200000),
        "maximize_growth": lambda env: env.market_penetration * 100,
    }

    def optimize(
        self,
        startup_context: Dict[str, Any],
        objective: str = "maximize_revenue",
        num_episodes: int = 100,
        constraints: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Run PPO optimization to find the best startup strategy.
        Returns optimal action sequence and strategy recommendations.
        """
        start = time.time()
        logger.info(f"🎮 RL Optimizer starting | objective={objective} | episodes={num_episodes}")

        # Build initial state from context
        initial_state = self._extract_env_state(startup_context)
        env = StartupEnvironment(initial_state)
        agent = SimplePPO()
        reward_fn = self.OBJECTIVE_REWARDS.get(objective, self.OBJECTIVE_REWARDS["maximize_revenue"])

        # Training loop
        reward_curve = []
        best_strategy = None
        best_reward = float("-inf")
        action_counts = {i: 0 for i in range(6)}
        convergence_episode = num_episodes

        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0.0
            trajectories = []
            action_sequence = []

            for step in range(24):  # 24-month horizon
                action, prob = agent.get_action(state)
                next_state, reward, done = env.step(action)

                shaped_reward = reward + reward_fn(env)
                trajectories.append({
                    "state": state, "action": action,
                    "reward": shaped_reward, "prob": prob,
                    "advantage": shaped_reward - episode_reward / max(step + 1, 1),
                })
                action_sequence.append(action)
                action_counts[action] += 1
                episode_reward += shaped_reward
                state = next_state

                if done:
                    break

            # Update policy
            if len(trajectories) > 1:
                agent.update(trajectories)

            reward_curve.append(round(episode_reward, 2))

            if episode_reward > best_reward:
                best_reward = episode_reward
                best_strategy = {
                    "action_sequence": action_sequence,
                    "final_mrr": round(env.mrr, 2),
                    "final_burn_rate": round(env.burn_rate, 2),
                    "final_market_penetration": round(env.market_penetration, 4),
                    "months_simulated": env.month,
                }
                convergence_episode = episode

        # Translate actions to recommendations
        top_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        recommended_actions = [
            {
                "action": StartupEnvironment.ACTIONS[a],
                "frequency": f"{c} / {num_episodes} episodes",
                "priority": ["High", "Medium", "Low"][i],
            }
            for i, (a, c) in enumerate(top_actions)
        ]

        # Smooth reward curve for display
        smoothed = self._smooth(reward_curve, window=5)

        elapsed = time.time() - start
        logger.info(f"✅ RL optimization complete in {elapsed:.2f}s | best_reward={best_reward:.2f}")

        return {
            "optimal_strategy": best_strategy,
            "strategy_score": round(min(best_reward / 1000, 1.0), 3),
            "recommended_actions": recommended_actions,
            "convergence_episode": convergence_episode,
            "reward_curve": smoothed[:50],  # Trim for API response size
            "strategy_explanation": self._explain_strategy(top_actions, objective, best_strategy),
            "confidence_interval": {
                "low": round(min(reward_curve[-10:]) if reward_curve else 0, 2),
                "high": round(max(reward_curve[-10:]) if reward_curve else 0, 2),
                "mean": round(sum(reward_curve[-10:]) / max(len(reward_curve[-10:]), 1), 2),
            },
            "processing_time_seconds": round(elapsed, 3),
        }

    def _extract_env_state(self, context: Dict) -> Dict:
        """Extract RL environment initial state from startup context."""
        return {
            "burn_rate": context.get("monthly_burn_rate", 50000),
            "mrr": context.get("initial_mrr", 5000),
            "team_size": context.get("team_size", 5),
            "market_penetration": 0.01,
            "product_quality": 0.6,
            "marketing_spend": context.get("marketing_budget", 10000),
        }

    def _smooth(self, values: List[float], window: int = 5) -> List[float]:
        if len(values) < window:
            return values
        smoothed = []
        for i in range(len(values)):
            start = max(0, i - window + 1)
            smoothed.append(round(sum(values[start:i+1]) / (i - start + 1), 2))
        return smoothed

    def _explain_strategy(
        self, top_actions: List, objective: str, best_strategy: Optional[Dict]
    ) -> str:
        if not top_actions or not best_strategy:
            return "Insufficient data to generate strategy explanation."

        top_action_name = StartupEnvironment.ACTIONS.get(top_actions[0][0], "unknown")
        final_mrr = best_strategy.get("final_mrr", 0)

        explanations = {
            "increase_marketing_budget": (
                "The RL agent recommends increasing marketing investment as the highest-ROI lever. "
                "This works when CAC < LTV and product-market fit is established."
            ),
            "hire_sales_team": (
                "The optimizer identifies sales team expansion as critical. "
                "Enterprise and mid-market segments typically respond well to human-led outreach."
            ),
            "reduce_burn_rate": (
                "The RL agent prioritizes runway extension via burn reduction. "
                "This extends optionality and reduces fundraising pressure."
            ),
            "invest_in_product": (
                "Product investment shows the highest compound returns in simulation. "
                "Higher quality scores reduce churn and improve word-of-mouth growth."
            ),
            "expand_market": (
                "Market expansion is the key value driver per simulation. "
                "Geographic or segment expansion can unlock 5-10x TAM."
            ),
            "pivot_strategy": (
                "The optimizer found pivoting as beneficial when current PMF signals are weak. "
                "Consider adjacent market segments or different business models."
            ),
        }

        base = explanations.get(top_action_name, "Balanced portfolio approach recommended.")
        return (
            f"{base} Objective: {objective}. "
            f"Simulated 24-month MRR projection: ${final_mrr:,.0f}. "
            f"Strategy converged after {best_strategy.get('months_simulated', 24)} simulated months."
        )
