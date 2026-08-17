"""
Description:
Model interfaces module that provides access to various LLM providers and machine learning components for the ResearchAgent agent.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date : 2025/03/10
"""

from .llm import get_default_llm

__all__ = ["get_default_llm"]
