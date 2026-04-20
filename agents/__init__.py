"""
AI Tactical Analyst - Multi-Agent System
=========================================
All 7 agents for football match analysis.
"""

from agents.perception_agent import PerceptionAgent
from agents.event_agent import EventAgent
from agents.fusion_agent import FusionAgent
from agents.reasoning_agent import ReasoningAgent
from agents.prediction_agent import PredictionAgent
from agents.copilot_agent import CopilotAgent
from agents.memory_agent import MemoryAgent

__all__ = [
    "PerceptionAgent", "EventAgent", "FusionAgent",
    "ReasoningAgent", "PredictionAgent", "CopilotAgent",
    "MemoryAgent",
]
