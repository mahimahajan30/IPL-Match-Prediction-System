from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict chase win probability for an IPL scenario.")
    parser.add_argument("--model-path", default="models/pipe.pkl")
    parser.add_argument("--batting-team", required=True)
    parser.add_argument("--bowling-team", required=True)
    parser.add_argument("--city", required=True)
    parser.add_argument("--runs-left", type=float, required=True)
    parser.add_argument("--balls-left", type=float, required=True)
    parser.add_argument("--wickets-left", type=float, required=True)
    parser.add_argument("--target-runs", type=float, required=True)
    parser.add_argument("--crr", type=float, required=True)
    parser.add_argument("--rrr", type=float, required=True)
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train it first using src/train.py.")

    with open(model_path, "rb") as f:
        pipe = pickle.load(f)

    sample = pd.DataFrame(
        [
            {
                "batting_team": args.batting_team,
                "bowling_team": args.bowling_team,
                "city": args.city,
                "runs_left": args.runs_left,
                "balls_left": args.balls_left,
                "wickets_left": args.wickets_left,
                "target_runs": args.target_runs,
                "crr": args.crr,
                "rrr": args.rrr,
            }
        ]
    )

    loss_prob, win_prob = pipe.predict_proba(sample)[0]
    print(f"Win probability for chasing team:  {win_prob * 100:.2f}%")
    print(f"Loss probability for chasing team: {loss_prob * 100:.2f}%")


if __name__ == "__main__":
    main()