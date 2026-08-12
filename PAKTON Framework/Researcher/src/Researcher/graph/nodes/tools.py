"""
Description:
Tool execution node for the Researcher agent that handles invocation of retrieval tools.
Processes tool calls from the graph workflow and aggregates retrieved documents from
multiple retrieval sources into the shared state.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""
from Researcher.types import RetrievalState


def retrieval_node(state: RetrievalState, tools=None):
    """Compatibility shim; the hand-written orchestrator calls retrievers directly."""
    return {"retrievedDocuments": state.get("retrievedDocuments", []) or []}
    
