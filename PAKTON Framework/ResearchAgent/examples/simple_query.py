"""
Description:
Simple usage example demonstrating how to initialize and use the ResearchAgent for basic legal research tasks.

Author: Raptopoulos Petros [petrosrapto@gmail.com]
Date : 2025/03/10
"""

from ResearchAgent import ResearchAgent

# Configure the agent
config = {
    "run_name": "Example Research"
}

# Initialize the agent
research_agent = ResearchAgent(config)

# Example 1: Direct index
print("\n=== Example 1: Direct Research ===\n")
results = research_agent.research("What does the contract say?")
