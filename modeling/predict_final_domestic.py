from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from final_domestic_forecast import LATEST_ARTIFACT_DIR, predict_from_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict final domestic gross from observed daily box office rows.")
    parser.add_argument(
        "--artifact-dir",
        default=str(LATEST_ARTIFACT_DIR),
        help="Path to a trained artifact bundle containing model.cbm and metadata.json",
    )
    parser.add_argument(
        "--input",
        help="Optional path to a JSON payload. If omitted, the script reads JSON from stdin.",
    )
    return parser.parse_args()


def load_payload(args: argparse.Namespace) -> dict:
    if args.input:
        return json.loads(Path(args.input).read_text(encoding="utf-8"))
    raw = sys.stdin.read()
    if not raw.strip():
        raise ValueError("No JSON payload provided on stdin")
    return json.loads(raw)


def main() -> None:
    args = parse_args()
    payload = load_payload(args)
    result = predict_from_payload(payload, Path(args.artifact_dir))
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
