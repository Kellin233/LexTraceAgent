"""
Description:
State definition for the Researcher agent workflow. Defines the RetrievalState TypedDict 
that manages data flow through the graph, including query, instructions, retrieved documents,
response context, and configuration with proper merging for parallel node operations.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date: 2025/03/10
"""
from typing import TypedDict, List, Dict, Any, Optional
from .document import Document

class RetrievalState(TypedDict, total=False):
    """State type for the Researcher agent.
    
    This defines the structure of data that flows through the agent's graph.
    Fields marked with Annotated and a combiner function will be properly
    merged when updated by parallel nodes in the graph.
    """
    
    # Query information
    query: Optional[str]
    # Instructions of the user
    instructions: Optional[str]
    
    # Documents retrieved from multiple sources
    # Will be combined when updated by parallel nodes
    retrievedDocuments: Optional[List[Document]]
    responseContext: List[Document] # the list of documents feeded to the response generator
    # Response information
    response: Optional[str]
    
    config: Optional[Dict[str, Any]]
    
    # Other configuration
    max_num_turns: Optional[int]
    messages: List[Dict[str, Any]]
    session_id: Optional[str]
    retrieval_mode: Optional[str]
    # Context index -> stable ID (chunk_id first, otherwise document_id, else "").
    citation_map: Optional[Dict[int, str]]
    tool_calling_enabled: Optional[bool]
    tool_calling_used: Optional[bool]
    tool_calling_fallback_reason: Optional[str]
