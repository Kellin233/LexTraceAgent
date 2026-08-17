# Experiments and Evaluation

This directory contains the offline evaluation code for the LexTrace framework. It is organized as a single unified quantitative evaluation runner; the legacy qualitative notebooks and result-display frontend have been removed.

## Directory Structure

```
Experiments and Evaluation/          # Directory for experiments and results
├── README.md                        # This file
└── Quantitative/                    # Quantitative evaluation methods
    ├── pakton_eval/                 # Unified evaluation library (client, judge, benchmarks)
    ├── run_eval.py                  # Run the current unified evaluation
    ├── run_judge.py                 # Run the LLM-as-judge step
    ├── run_matrix.py                # Run the model matrix comparison
    ├── requirements-judge.txt       # Judge dependencies
    ├── PAKTON_EVALUATION_GUIDE.md   # Current unified evaluation protocol and commands
    ├── RAG Performance - LegalBenchRAG/legalbenchrag/   # Required `legalbenchrag` dependency package for the LegalBenchRAG benchmark
    └── tests/                       # Evaluation tests
```

> The `legalbenchrag` package under `RAG Performance - LegalBenchRAG/legalbenchrag/` is a runtime dependency of `pakton_eval/benchmarks/legalbenchrag.py` and must be kept installable (e.g. `pip install -e` or on `PYTHONPATH`).

## Overview

The evaluation exercises the EvidenceAgent-based one-shot classification path against legal benchmarks. See [`Quantitative/PAKTON_EVALUATION_GUIDE.md`](Quantitative/PAKTON_EVALUATION_GUIDE.md) for the refactored unified evaluation protocol and commands.
