from __future__ import annotations


def create_interrogation_tool(config=None):
    from Interrogator import Interrogator

    interrogator = Interrogator(config or {})

    def interrogation(userQuery: str, userContext: str = "", userInstructions: str = ""):
        return interrogator.interrogation(userQuery, userContext, userInstructions)

    return interrogation

