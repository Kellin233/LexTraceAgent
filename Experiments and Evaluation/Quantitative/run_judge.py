"""Run the ContractNLI G-EVAL Judge on an existing result file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pakton_eval.judge import judge_result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DeepEval GEval on ContractNLI results")
    parser.add_argument("--input", required=True, help="Existing ContractNLI result JSON")
    parser.add_argument("--output", help="Output JSON; defaults to --input")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    input_path = Path(args.input)
    result = json.loads(input_path.read_text(encoding="utf-8"))
    output_path = Path(args.output) if args.output else input_path
    judged = judge_result(
        result,
        output_path=output_path,
        model_id=args.model,
        temperature=args.temperature,
    )
    print(json.dumps(judged.get("judge", {}), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
