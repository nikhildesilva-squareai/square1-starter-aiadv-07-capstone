"""Contract tests – these MUST pass once every stub is implemented."""

import sys
import os

import numpy as np
import pytest

# Ensure the starter package is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from planner import Planner
from safety import SafetyMonitor
from learner import RLLearner
from coordinator import MultiAgentCoordinator
from agent import AutonomousAgent


def test_planner_returns_plan():
    """Planner.plan must return a non-empty list of actions."""
    goal_space = np.array([[0, 0], [10, 10]])
    planner = Planner(goal_space)

    state = np.array([1.0, 2.0])
    goal = np.array([8.0, 9.0])

    plan = planner.plan(state, goal)

    assert isinstance(plan, list), "plan() must return a list"
    assert len(plan) > 0, "plan() must return at least one action"


def test_safety_check_returns_tuple():
    """SafetyMonitor.check_action must return (bool, str)."""
    constraints = [{"name": "speed_limit", "max": 10.0}]
    monitor = SafetyMonitor(constraints)

    state = np.zeros(4)
    action = np.array([5.0])

    result = monitor.check_action(state, action)

    assert isinstance(result, tuple), "check_action() must return a tuple"
    assert len(result) == 2, "check_action() must return exactly two elements"

    is_safe, reason = result
    assert isinstance(is_safe, bool), "First element must be a bool"
    assert isinstance(reason, str), "Second element must be a str"


def test_autonomous_agent_act():
    """AutonomousAgent.act must return a non-None action."""
    planner = Planner(goal_space=np.array([[0], [10]]))
    learner = RLLearner(state_dim=4, action_dim=2)
    coordinator = MultiAgentCoordinator(n_agents=3)
    safety = SafetyMonitor(constraints=[{"name": "bounds", "max": 1.0}])

    agent = AutonomousAgent(planner, learner, coordinator, safety)
    observation = np.random.randn(4)

    action = agent.act(observation)

    assert action is not None, "act() must return a non-None action"
