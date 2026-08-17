class GraphBuilder:
    """Compatibility facade for the removed indexing graph."""

    def __init__(self):
        self.indexers = {}

    def add_indexer(self, name, indexer):
        self.indexers[name] = indexer

    def build(self):
        return self

    def compile(self, memory_saver=None, run_name="Orchestrator"):
        return self

