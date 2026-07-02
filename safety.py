"""Safety module – constraint checking and violation logging."""

from __future__ import annotations

import numpy as np


class SafetyMonitor:
    """Monitors proposed actions against a set of safety constraints.

    Students must implement constraint evaluation, violation logging,
    and summary reporting.
    """

    def __init__(self, constraints: list[dict]) -> None:
        """Initialise the safety monitor.

        Parameters
        ----------
        constraints : list[dict]
            Each dict describes one constraint, e.g.
            ``{"name": "speed_limit", "max": 10.0}``.
        """
        self.constraints = constraints

    def check_action(
        self,
        state: np.ndarray,
        proposed_action: np.ndarray,
    ) -> tuple[bool, str]:
        """Evaluate whether *proposed_action* is safe in the given *state*.

        Parameters
        ----------
        state : np.ndarray
            Current environment state.
        proposed_action : np.ndarray
            The action the agent intends to execute.

        Returns
        -------
        tuple[bool, str]
            ``(is_safe, reason)`` – *reason* is empty when safe.
        """
        raise NotImplementedError("Implement constraint checking")

    def log_violation(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reason: str,
    ) -> None:
        """Record a safety violation for later review.

        Parameters
        ----------
        state : np.ndarray
        action : np.ndarray
        reason : str
        """
        raise NotImplementedError("Implement violation logging")

    def get_violation_report(self) -> list[dict]:
        """Return a summary of all logged violations.

        Returns
        -------
        list[dict]
            Each entry contains keys ``state``, ``action``, ``reason``, ``timestamp``.
        """
        raise NotImplementedError("Implement violation report generation")
