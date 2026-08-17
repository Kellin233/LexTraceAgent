"""
Description:
Simple usage example of the Orchestrator agent. Demonstrates basic configuration
and indexing functionality with vector database backend.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date : 2025/03/10
"""

from Orchestrator import Orchestrator

# Configure the agent
config = {
    "enable_vectordb": True,
    "run_name": "Example Index"
}

# Initialize the Orchestrator
orchestrator = Orchestrator(config)

# Example 1: Direct index
print("\n=== Example 1: Direct Index ===\n")
results = orchestrator.index()
