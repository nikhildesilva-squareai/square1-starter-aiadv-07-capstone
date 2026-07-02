"""Coordinator module – multi-agent task assignment and synchronisation."""

from __future__ import annotations


class MultiAgentCoordinator:
    """Coordinates multiple sub-agents working toward a shared objective.

    Students must implement task decomposition, barrier synchronisation,
    and result aggregation.
    """

    def __init__(self, n_agents: int) -> None:
        """Initialise the coordinator.

        Parameters
        ----------
        n_agents : int
            Number of sub-agents to coordinate.
        """
        self.n_agents = n_agents

    def assign_tasks(self, tasks: list) -> dict:
        """Distribute *tasks* across the available agents.

        Parameters
        ----------
        tasks : list
            A list of task descriptors to be assigned.

        Returns
        -------
        dict
            Mapping of ``{agent_id: [assigned_tasks]}``.
        """
        raise NotImplementedError("Implement task assignment strategy")

    def synchronise(self) -> None:
        """Barrier-synchronise all agents before proceeding.

        Blocks until every agent has reached this point.
        """
        raise NotImplementedError("Implement barrier synchronisation")

    def aggregate_results(self, results: list):
        """Combine individual agent results into a single output.

        Parameters
        ----------
        results : list
            Per-agent result objects.

        Returns
        -------
        object
            Aggregated result.
        """
        raise NotImplementedError("Implement result aggregation")
