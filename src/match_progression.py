from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocess import build_feature_dataframe, load_data


def compute_match_progression(final_df: pd.DataFrame, match_id: int, pipe):
    match = final_df[final_df["match_id"] == match_id].sort_values(["over", "ball"]).copy()
    match = match[match["ball"] == 6].copy()

    if match.empty:
        raise ValueError(f"No end-of-over rows found for match_id={match_id}. Try another match_id.")

    feature_cols = [
        "batting_team",
        "bowling_team",
        "city",
        "runs_left",
        "balls_left",
        "wickets_left",
        "target_runs",
        "crr",
        "rrr",
    ]
    temp = match[feature_cols + ["current_score", "over"]].copy()
    probs = pipe.predict_proba(temp[feature_cols])

    temp["lose"] = np.round(probs[:, 0] * 100, 1)
    temp["win"] = np.round(probs[:, 1] * 100, 1)
    temp["end_of_over"] = range(1, temp.shape[0] + 1)

    target = int(match["target_runs"].iloc[0])

    runs = temp["current_score"].tolist()
    prev_runs = [0] + runs[:-1]
    temp["runs_after_over"] = np.array(runs) - np.array(prev_runs)

    wickets_remaining = match["wickets_left"].tolist()
    prev_wickets = [10] + wickets_remaining[:-1]
    temp["wickets_in_over"] = np.array(prev_wickets) - np.array(wickets_remaining)

    return temp[["end_of_over", "runs_after_over", "wickets_in_over", "lose", "win"]], target


def plot_progression(progression_df: pd.DataFrame, target: int, output_path: str):
    plt.figure(figsize=(16, 8))
    plt.bar(progression_df["end_of_over"], progression_df["runs_after_over"], label="Runs per Over")
    plt.plot(
        progression_df["end_of_over"],
        progression_df["wickets_in_over"] * 10,
        linewidth=3,
        label="Wickets per Over (x10)",
    )
    plt.plot(progression_df["end_of_over"], progression_df["win"], linewidth=3, label="Win Probability")
    plt.plot(progression_df["end_of_over"], progression_df["lose"], linewidth=3, label="Loss Probability")
    plt.title(f"Chase Progression | Target = {target}")
    plt.xlabel("End of Over")
    plt.ylabel("Values / Probability (%)")
    plt.xticks(range(1, progression_df.shape[0] + 1))
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.3)
    plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create match progression plot for a specific IPL match.")
    parser.add_argument("--matches", default="data/raw/matches.csv")
    parser.add_argument("--deliveries", default="data/raw/deliveries.csv")
    parser.add_argument("--model-path", default="models/pipe.pkl")
    parser.add_argument("--match-id", type=int, required=True)
    parser.add_argument("--output-plot", default="outputs/match_progression.png")
    parser.add_argument("--output-csv", default="outputs/match_progression.csv")
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model not found at {args.model_path}. Train it first using src/train.py.")

    with open(args.model_path, "rb") as f:
        pipe = pickle.load(f)

    matches, deliveries = load_data(args.matches, args.deliveries)
    final_df = build_feature_dataframe(matches, deliveries)
    progression_df, target = compute_match_progression(final_df, args.match_id, pipe)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    progression_df.to_csv(args.output_csv, index=False)
    plot_progression(progression_df, target, args.output_plot)

    print(f"Saved progression CSV to: {args.output_csv}")
    print(f"Saved progression plot to: {args.output_plot}")


if __name__ == "__main__":
    main()