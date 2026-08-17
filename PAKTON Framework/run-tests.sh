#!/usr/bin/env bash
# One-command bootstrap + test runner for the PAKTON agent packages.
#
# Usage:
#   ./run-tests.sh            # run all unit suites (packages expected importable)
#   ./run-tests.sh --install  # editable-install the three packages first, then run
#   ./run-tests.sh --help
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL=0

for arg in "$@"; do
  case "$arg" in
    --install) INSTALL=1 ;;
    --help|-h)
      echo "Usage: $0 [--install]"
      echo "  --install  pip install --no-deps -e the three agent packages first"
      echo "  (default)  run all unit suites using the packages already on the path"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [ "$INSTALL" -eq 1 ]; then
  echo "==> Installing EvidenceAgent, ResearchAgent, Orchestrator (editable, no deps)"
  # Runtime dependencies are already declared by API/requirements.txt; the
  # agent packages share the same Python environment, so --no-deps keeps the
  # install fast and avoids downgrading anything.
  python -m pip install --no-deps -e "$ROOT/EvidenceAgent" \
                          -e "$ROOT/ResearchAgent" \
                          -e "$ROOT/Orchestrator"
fi

# Framework root makes `API.*` importable (tokenizer, citations, models);
# the three src dirs make the agent top-level packages importable from any
# working directory without a manual sys.path edit.
export PYTHONPATH="$ROOT:$ROOT/EvidenceAgent/src:$ROOT/ResearchAgent/src:$ROOT/Orchestrator/src${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Running EvidenceAgent, ResearchAgent and Orchestrator unit suites"
python -m pytest \
  "$ROOT/EvidenceAgent/tests" \
  "$ROOT/ResearchAgent/tests" \
  "$ROOT/Orchestrator/tests" \
  "$@"

echo "==> Running API unit modules (live integration scripts excluded)"
python -m pytest \
  "$ROOT/API/tests/test_direct_context.py" \
  "$ROOT/API/tests/test_chunker_boundaries.py" \
  "$ROOT/API/tests/test_research_helpers.py"

echo "==> All suites finished"
