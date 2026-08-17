"""Compatibility facade for the removed graph builder."""


class GraphBuilder:
    """Old callers can still register components; execution is now hand-written."""

    def __init__(self):
        self.retrievers = {}

    def add_retriever(self, name, retriever):
        self.retrievers[name] = retriever

    def build(self):
        return self

    def compile(self, memory_saver=None, run_name: str = "EvidenceAgent"):
        return self

    def invoke(self, state, config=None):
        from EvidenceAgent.agent import EvidenceAgent

        return EvidenceAgent({"mode": state.get("config", {}).get("mode", "hybrid")}).search(
            state["query"],
            instructions=state.get("instructions", ""),
            config=state.get("config", {}),
            session_id=state.get("session_id"),
        )

