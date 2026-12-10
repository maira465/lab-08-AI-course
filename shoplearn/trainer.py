"""Q-learning that can stop, save itself and continue exactly where it stopped."""
import json
import operator
import os

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
FORMAT_VERSION = 1
DEFAULTS = {"alpha": 0.5, "half_life": 50.0, "epsilon": 0.2}


class CheckpointError(Exception):
    """The checkpoint is missing, unreadable, damaged or cannot be written."""


def check_settings(alpha, half_life, epsilon):
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if not half_life > 0.0:
        raise ValueError(f"half-life must be > 0, got {half_life}")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")


class Trainer:
    """The loop of ``run_q_learning`` with its whole state kept in one object."""

    def __init__(self, fee, seed, alpha=DEFAULTS["alpha"], half_life=DEFAULTS["half_life"],
                 epsilon=DEFAULTS["epsilon"]):
        check_settings(alpha, half_life, epsilon)
        self.fee, self.seed = fee, seed
        self.alpha, self.half_life, self.epsilon = alpha, half_life, epsilon
        self.params = ShopParams(order_fixed_cost=fee)
        self.mask = legal_mask(self.params)
        self.q = np.zeros(self.mask.shape)
        self.q[~self.mask] = -np.inf
        self.visits = np.zeros(self.mask.shape)
        self.days_trained = 0
        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        self.agent_rng = np.random.default_rng(agent_seed)
        self.env = InventoryEnv(self.params)
        self.state, _ = self.env.reset(seed=env_seed)

    def run(self, days):
        for _ in range(days):
            action = int(epsilon_greedy(self.q, self.state, self.epsilon, self.mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = self.alpha / (1.0 + self.visits[self.state, action] / self.half_life)
            self.visits[self.state, action] += 1
            q_update(self.q, self.state, action, reward, next_state, step, GAMMA, self.mask)
            self.state = next_state
            self.days_trained += 1
            if terminated or truncated:
                self.state, _ = self.env.reset()  # keeps the demand stream going

    def to_dict(self):
        return {
            "format_version": FORMAT_VERSION,
            "fee": self.fee, "seed": self.seed,
            "alpha": self.alpha, "half_life": self.half_life, "epsilon": self.epsilon,
            "days_trained": self.days_trained,
            "q": np.where(self.mask, self.q, 0.0).tolist(),  # -inf is not valid JSON
            "visits": self.visits.tolist(),
            "env": self.env.get_state(),
            "agent_rng": self.agent_rng.bit_generator.state,
        }

    def save(self, path):
        """Write atomically: the old file stays whole if anything fails before the rename."""
        tmp = f"{path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f)
            os.replace(tmp, path)
        except OSError as exc:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise CheckpointError(f"cannot write {path}: {exc.strerror or exc}") from None

    @classmethod
    def load(cls, path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            raise CheckpointError(f"checkpoint not found: {path}") from None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"checkpoint {path} is damaged or unreadable ({exc})") from None
        try:
            if data["format_version"] != FORMAT_VERSION:
                raise ValueError(f"unsupported format version {data['format_version']!r}")
            t = cls(operator.index(data["fee"]), operator.index(data["seed"]),
                    float(data["alpha"]), float(data["half_life"]), float(data["epsilon"]))
            q = np.array(data["q"], dtype=float)
            visits = np.array(data["visits"], dtype=float)
            if q.shape != t.mask.shape or visits.shape != t.mask.shape:
                raise ValueError("tables have the wrong shape")
            if not np.isfinite(q).all() or not np.isfinite(visits).all() or (visits < 0).any():
                raise ValueError("tables contain bad numbers")
            t.q = np.where(t.mask, q, -np.inf)
            t.visits = visits
            t.days_trained = operator.index(data["days_trained"])
            if t.days_trained < 0:
                raise ValueError("negative days_trained")
            t.env.set_state(data["env"])
            stock = t.env.get_state()["stock"]
            if stock is None:
                raise ValueError("environment state has no stock")
            t.state = stock
            t.agent_rng = np.random.default_rng(0)
            t.agent_rng.bit_generator.state = data["agent_rng"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointError(f"checkpoint {path} is damaged ({exc})") from None
        return t