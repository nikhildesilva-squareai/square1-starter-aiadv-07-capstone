"""Autonomous agent – top-level integration of all sub-systems."""

from __future__ import annotations

import numpy as np

from planner import Planner
from learner import RLLearner
from coordinator import MultiAgentCoordinator
from safety import SafetyMonitor


class AutonomousAgent:
    """End-to-end autonomous agent that plans, learns, coordinates, and
    operates safely.

    Students must wire the perception → planning → safety-check → execution
    loop inside *act*, delegate learning updates to *train_step*, and
    aggregate status from every sub-system in *report_status*.
    """

    def __init__(
        self,
        planner: Planner,
        learner: RLLearner,
        coordinator: MultiAgentCoordinator,
        safety_monitor: SafetyMonitor,
    ) -> None:
        self.planner = planner
        self.learner = learner
        self.coordinator = coordinator
        self.safety_monitor = safety_monitor

    def act(self, observation: np.ndarray):
        """Perceive, plan, safety-check, and execute one step.

        Parameters
        ----------
        observation : np.ndarray
            Raw observation from the environment.

        Returns
        -------
        object
            The action actually executed (after safety filtering).
        """
        raise NotImplementedError(
            "Implement the perceive → plan → check → execute loop"
        )

    def train_step(self) -> dict:
        """Run one training iteration on the learner.

        Returns
        -------
        dict
            Training metrics forwarded from the learner.
        """
        raise NotImplementedError("Implement training delegation")

    def report_status(self) -> dict:
        """Aggregate status from planner, learner, coordinator, and safety.

        Returns
        -------
        dict
            Combined status report.
        """
        raise NotImplementedError("Implement status aggregation")
