from __future__ import annotations


def create_research_tool(config=None):
    from ResearchAgent import ResearchAgent

    research_agent = ResearchAgent(config or {})

    def research(userQuery: str, userContext: str = "", userInstructions: str = ""):
        return research_agent.research(userQuery, userContext, userInstructions)

    return research
