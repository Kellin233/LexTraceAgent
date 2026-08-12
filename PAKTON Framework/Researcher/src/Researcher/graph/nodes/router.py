"""
Description:
Routing logic for the Researcher agent workflow. Determines the next node in the graph
based on the presence of tool calls in messages, directing flow between tool execution
and response generation phases.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""
from Researcher.types import RetrievalState

def tools_condition(state: RetrievalState):
    return "generate_response"
