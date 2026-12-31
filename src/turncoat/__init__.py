"""Turncoat: notices when an AI agent has been turned against its user, before the tool call runs."""

from .guard import Decision, Guard, Session, Verdict
from .policy import Policy

__all__ = ["Decision", "Guard", "Policy", "Session", "Verdict"]
__version__ = "0.1.0"
