"""Exact-rational laboratory for finite-horizon MDP policy optimization."""

from .core import (  # noqa: F401
    MDP, chain_mdp, inventory_mdp, objective, optimal, policy_iteration,
    ppg, random_mdp, stationarity_residual,
)

__version__ = "0.1.0"
