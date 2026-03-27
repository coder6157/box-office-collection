from __future__ import annotations

import argparse
import json

from final_domestic_forecast import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the rolling final domestic forecast model.")
    parser.add_argument(
        "--min-final-domestic-train",
        type=float,
        default=0.0,
        help="Exclude training examples for movies with final domestic gross below this threshold.",
    )
    args = parser.parse_args()

    result = train_model(min_final_domestic_train=args.min_final_domestic_train)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
