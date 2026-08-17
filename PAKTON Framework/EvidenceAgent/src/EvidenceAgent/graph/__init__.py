"""
Description:
Compatibility module for callers that still import the old builder path.
Contains the graph builder and node implementations for orchestrating
the retrieval and response generation pipeline.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""
from .builder import GraphBuilder

__all__ = ["GraphBuilder"]
