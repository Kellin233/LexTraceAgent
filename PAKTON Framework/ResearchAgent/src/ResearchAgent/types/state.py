"""
Description:
State definition for the ResearchAgent agent that maintains conversation context, user queries, ResearchAgent progress, and configuration settings throughout the workflow.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date : 2025/03/10
"""
from typing import TypedDict, List, Dict, Any, Optional
from typing import Annotated

class ResearchState(TypedDict, total=False):
    """
        State type for the ResearchAgent.
    """
    userQuery: str # The question the user wants to be answered
    userContext: Optional[str] # Additional context provided by the user
    userInstructions: Optional[str] # Additional instructions for the ResearchAgent
    max_num_turns: int # Number of ResearchAgent turns

    interrogation: str # persisted response field retained for schema compatibility
    report: str # ResearchAgent report
    conclusion: str # ResearchAgent conclusion

    config: Optional[Dict[str, Any]]
    messages: List[Dict[str, Any]]
    questions: List[str]
    answers: List[str]
    turns: List[Dict[str, Any]]
    rounds: List[Dict[str, Any]]
    gaps: List[str]
    convergence_telemetry: List[Dict[str, Any]]
    research_context: Dict[str, Any]
    responseContext: List[Any]
    stop_reason: Optional[str]
