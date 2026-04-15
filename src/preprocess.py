from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_TEAMS = [
    "Sunrisers Hyderabad",
    "Mumbai Indians",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Kings XI Punjab",
    "Chennai Super Kings",
    "Rajasthan Royals",
    "Delhi Capitals",
]

TEAM_REPLACEMENTS = {
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Delhi Daredevils": "Delhi Capitals",
}

CITY_FALLBACK = {
    "Royal Challengers Bangalore": "Bengaluru",
    "Chennai Super Kings": "Chennai",
    "Kings XI Punjab": "Mohali",
    "Punjab Kings": "Mohali",
    "Kolkata Knight Riders": "Kolkata",
    "Delhi Capitals": "Delhi",
    "Rajasthan Royals": "Jaipur",
    "Mumbai Indians": "Mumbai",
    "Sunrisers Hyderabad": "Hyderabad",
}


def _standardize_team_name(team: pd.Series) -> pd.Series:
    return team.replace(TEAM_REPLACEMENTS)


def load_data(matches_path: str | Path, deliveries_path: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)
    return matches, deliveries


def prepare_match_dataframe(matches: pd.DataFrame) -> pd.DataFrame:
    matches = matches.copy()

    if "id" not in matches.columns:
        raise ValueError("matches.csv must contain an 'id' column.")

    for col in ["team1", "team2"]:
        if col not in matches.columns:
            raise ValueError(f"matches.csv must contain '{col}' column.")
        matches[col] = _standardize_team_name(matches[col])

    if "winner" in matches.columns:
        matches["winner"] = _standardize_team_name(matches["winner"])

    if "city" not in matches.columns:
        matches["city"] = np.nan

    if "dl_applied" in matches.columns:
        matches = matches[matches["dl_applied"] == 0].copy()

    matches = matches[
        matches["team1"].isin(DEFAULT_TEAMS) &
        matches["team2"].isin(DEFAULT_TEAMS)
    ].copy()

    return matches


def prepare_delivery_dataframe(deliveries: pd.DataFrame) -> pd.DataFrame:
    deliveries = deliveries.copy()

    required_cols = {"match_id", "inning", "batting_team", "bowling_team", "total_runs", "over", "ball"}
    missing = required_cols - set(deliveries.columns)
    if missing:
        raise ValueError(f"deliveries.csv is missing required columns: {sorted(missing)}")

    for col in ["batting_team", "bowling_team"]:
        deliveries[col] = _standardize_team_name(deliveries[col])

    return deliveries


def build_feature_dataframe(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> pd.DataFrame:
    matches = prepare_match_dataframe(matches)
    deliveries = prepare_delivery_dataframe(deliveries)

    first_innings_total = (
        deliveries.groupby(["match_id", "inning"], as_index=False)["total_runs"]
        .sum()
        .query("inning == 1")
        .rename(columns={"total_runs": "target_runs"})
    )

    match_df = matches.merge(first_innings_total[["match_id", "target_runs"]], left_on="id", right_on="match_id")

    keep_cols = ["match_id", "city", "winner", "target_runs"]
    match_df = match_df[keep_cols]

    second_innings = deliveries[deliveries["inning"] == 2].copy()
    df = match_df.merge(second_innings, on="match_id", how="inner")

    df["city"] = df["city"].fillna("Missing")

    def fill_city(row: pd.Series) -> str:
        if row["city"] != "Missing":
            return row["city"]
        return CITY_FALLBACK.get(row["batting_team"], CITY_FALLBACK.get(row["bowling_team"], "Unknown"))

    df["city"] = df.apply(fill_city, axis=1)

    if "player_dismissed" in df.columns:
        dismissed = df["player_dismissed"].fillna("0").astype(str).ne("0").astype(int)
    else:
        dismissed = pd.Series(0, index=df.index)

    df = df.sort_values(["match_id", "over", "ball"]).copy()
    df["current_score"] = df.groupby("match_id")["total_runs"].cumsum()
    df["runs_left"] = df["target_runs"] + 1 - df["current_score"]
    df["balls_left"] = 120 - (df["over"] * 6 + df["ball"])
    df["wickets_left"] = 10 - dismissed.groupby(df["match_id"]).cumsum()

    balls_bowled = 120 - df["balls_left"]
    df["crr"] = np.where(balls_bowled > 0, (df["current_score"] * 6) / balls_bowled, 0.0)
    df["rrr"] = np.where(df["balls_left"] > 0, (df["runs_left"] * 6) / df["balls_left"], 0.0)

    df["result"] = (df["batting_team"] == df["winner"]).astype(int)

    final_df = df[
        [
            "match_id",
            "batting_team",
            "bowling_team",
            "city",
            "runs_left",
            "balls_left",
            "wickets_left",
            "target_runs",
            "crr",
            "rrr",
            "result",
            "over",
            "ball",
            "current_score",
        ]
    ].copy()

    final_df = final_df.replace([np.inf, -np.inf], np.nan).dropna()
    final_df = final_df[final_df["balls_left"] > 0].copy()

    return final_df


def split_features_target(final_df: pd.DataFrame):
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
    X = final_df[feature_cols].copy()
    y = final_df["result"].copy()
    return X, y