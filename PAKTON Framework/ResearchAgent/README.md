# ResearchAgent

ResearchAgent is the multi-turn question-planning and legal-report synthesis component of the current LexTrace runtime. Its implementation is a plain-Python control loop in `src/ResearchAgent/agent.py`; it does not require a LangGraph server.

## Role

ResearchAgent does not retrieve database chunks directly. It turns a user's legal question into focused EvidenceAgent questions, uses the EvidenceAgent callback to obtain contract evidence, and combines the results into a report and conclusion.

The runtime loop is:

```text
generate up to 3 complementary questions
  -> concurrent EvidenceAgent callbacks
  -> ordered global evidence/citation merge
  -> report update and sufficiency decision
  -> gaps drive the next round when needed
  -> ...
  -> final summary
  -> final conclusion
```

The workflow is entered when `evidence_callback` is supplied. Without a callback, the class retains a compatibility direct mode that generates a report and conclusion without running an EvidenceAgent turn.

## Production entry points

- `POST /research/` creates a ResearchJob and the Celery worker directly creates ResearchAgent plus an EvidenceAgent callback (`API/tasks.py:513-595`).
- `POST /query/sse` and `POST /query/stream_steps/sse` use the Orchestrator facade, which can construct the same loop.

Each EvidenceAgent turn is scoped to the current `session_id` and frozen document IDs. ResearchAgent does not choose the database, embedding model, or retrieval scope.

## State and turns

The API accepts 1–5 supervisor rounds and defaults to 3. Each round contains up to three EvidenceAgent branches. ResearchAgent stores:

- original query, context, and instructions;
- questions and answers;
- formatted conversation messages;
- current report and final summary;
- accumulated response context and citation mappings;
- ordered branch traces, grouped rounds, gaps, convergence and tool-calling metadata.

After each concurrent round, ResearchAgent merges branch results in generated-question order, de-duplicates evidence, remaps local citation numbers to one global index, updates the report, and evaluates accumulated-evidence sufficiency.

The loop stops on sufficient evidence, the round limit, or unusable follow-up generation. A failed EvidenceAgent branch becomes an empty result and does not cancel other branches.

## Models and prompts

The development runtime uses OpenAI-compatible endpoints configured in `deployment/development/config.researcher.yaml`:

- question generation and sufficiency evaluation: `deepseek-v4-flash`, temperature 0;
- report generation/refinement: `deepseek-v4-flash`, temperature 0;
- final conclusion: `deepseek-v4-pro`, temperature 0.

The prompt templates are in `src/ResearchAgent/utils/prompts.py` and are invoked by `agent.py` for first questions, follow-ups, reports, refinement, final summary, and conclusion.

## API result

The final result includes `report`, `conclusion`, `interrogation`/`final_summary`, questions, answers, turn traces, response context, citation mappings, stop reason, and loop/tool-calling metadata. The API persists continuation state using its conversation-state repository and ResearchJob records.

## Runtime boundary

This README intentionally does not describe historical GraphBuilder, MemorySaver, LangGraph, or multi-provider behavior. Those descriptions do not match the current runtime implementation.
