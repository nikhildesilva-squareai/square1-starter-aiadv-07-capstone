"""Learner module – reinforcement-learning component."""

from __future__ import annotations

import numpy as np


class RLLearner:
    """Reinforcement-learning agent that selects actions and improves via experience.

    Students must wire up a replay buffer, a policy network (e.g. DQN / PPO),
    and a training loop.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
    ) -> None:
        """Initialise the learner.

        Parameters
        ----------
        state_dim : int
            Dimensionality of the state / observation space.
        action_dim : int
            Dimensionality of the action space.
        lr : float
            Learning rate for the optimiser.
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr

    def select_action(self, state: np.ndarray):
        """Choose an action given the current state.

        Parameters
        ----------
        state : np.ndarray
            Current observation.

        Returns
        -------
        int or np.ndarray
            The selected action.
        """
        raise NotImplementedError("Implement action selection (e.g. epsilon-greedy)")

    def store_transition(
        self,
        state: np.ndarray,
        action,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition tuple in the replay buffer.

        Parameters
        ----------
        state : np.ndarray
        action : int or np.ndarray
        reward : float
        next_state : np.ndarray
        done : bool
        """
        raise NotImplementedError("Implement replay-buffer storage")

    def learn(self) -> dict:
        """Sample a batch from the buffer and update the policy.

        Returns
        -------
        dict
            Training metrics (e.g. ``{"loss": ..., "q_mean": ...}``).
        """
        raise NotImplementedError("Implement learning update")
