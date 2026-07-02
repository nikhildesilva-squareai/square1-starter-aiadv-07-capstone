"""Planner module – hierarchical search-based planning."""

from __future__ import annotations

import numpy as np


class Planner:
    """Plans action sequences to reach a goal from the current state.

    Students must implement graph/tree-search (e.g. A*, MCTS) inside
    *plan* and a repair strategy inside *replan*.
    """

    def __init__(self, goal_space: np.ndarray) -> None:
        """Initialise the planner.

        Parameters
        ----------
        goal_space : np.ndarray
            Array describing the valid goal configurations.
        """
        self.goal_space = goal_space

    def plan(self, current_state: np.ndarray, goal: np.ndarray) -> list:
        """Return an ordered sequence of actions from *current_state* to *goal*.

        Parameters
        ----------
        current_state : np.ndarray
            The agent's current observation / state vector.
        goal : np.ndarray
            The desired goal state.

        Returns
        -------
        list
            Ordered action sequence leading toward the goal.
        """
        raise NotImplementedError("Implement search-based planning")

    def replan(
        self,
        current_state: np.ndarray,
        goal: np.ndarray,
        failed_action,
    ) -> list:
        """Re-plan after *failed_action* could not be executed.

        Parameters
        ----------
        current_state : np.ndarray
            The state the agent is in after the failure.
        goal : np.ndarray
            The original goal.
        failed_action
            The action that failed.

        Returns
        -------
        list
            A new action sequence that avoids the failed action.
        """
        raise NotImplementedError("Implement re-planning strategy")
