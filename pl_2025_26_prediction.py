"""
EPL 2025/26 Table Prediction (Random Forest)

Overview
--------
This script learns from historical Premier League seasons (CSV files) and
predicts the final table for 2025/26. Each season is summarized per club
(points, W/D/L, GF/GA, GD). A RandomForestClassifier is trained to map a
club’s statistics from season n to its finishing position in season n+1.
Because 2024/25 results aren’t assumed to be available, the most recent
training features come from 2023/24. Promoted clubs (Leeds United, Burnley,
Sunderland) are given baseline features derived from the average of the
bottom-three clubs in the previous season.

Data format
-----------
CSV files (e.g., eng1_2018-19.csv ... eng1_2023-24.csv) list every match with
columns like: Date, Team 1, FT, HT, Team 2. The FT column is the full-time
score "x-y". Each file covers 380 matches (20 clubs × 38 games).

Usage
-----
Place the season CSVs alongside this script or update the paths below, then:

    python pl_2025_26_prediction.py

Dependencies: pandas, numpy, scikit-learn
"""

import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def parse_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split the 'FT' column (e.g., '2-1') into integer goal columns.
    Returns a copy with 'home_goals' and 'away_goals' added.
    """
    out = df.copy()
    goals = out["FT"].str.split("-", expand=True)
    out["home_goals"] = goals[0].astype(int)
    out["away_goals"] = goals[1].astype(int)
    return out


def aggregate_season(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-team stats for a season and compute a final table order.

    Input columns expected: 'Team 1', 'Team 2', 'home_goals', 'away_goals'.
    Output columns (one row per team): team, points, wins, draws, losses,
    goals_for, goals_against, goal_diff, position.
    """
    totals: Dict[str, Dict[str, int]] = defaultdict(lambda: {
        "points": 0, "wins": 0, "draws": 0, "losses": 0,
        "goals_for": 0, "goals_against": 0
    })

    for _, row in matches.iterrows():
        home, away = row["Team 1"], row["Team 2"]
        hg, ag = row["home_goals"], row["away_goals"]

        # goals
        totals[home]["goals_for"] += hg
        totals[home]["goals_against"] += ag
        totals[away]["goals_for"] += ag
        totals[away]["goals_against"] += hg

        # result → points
        if hg > ag:            # home win
            totals[home]["points"] += 3
            totals[home]["wins"] += 1
            totals[away]["losses"] += 1
        elif hg < ag:          # away win
            totals[away]["points"] += 3
            totals[away]["wins"] += 1
            totals[home]["losses"] += 1
        else:                  # draw
            totals[home]["points"] += 1
            totals[away]["points"] += 1
            totals[home]["draws"] += 1
            totals[away]["draws"] += 1

    rows = []
    for team, s in totals.items():
        rows.append({
            "team": team,
            "points": s["points"],
            "wins": s["wins"],
            "draws": s["draws"],
            "losses": s["losses"],
            "goals_for": s["goals_for"],
            "goals_against": s["goals_against"],
            "goal_diff": s["goals_for"] - s["goals_against"],
        })
    table = pd.DataFrame(rows).sort_values(
        ["points", "goal_diff", "goals_for"], ascending=[False, False, False]
    ).reset_index(drop=True)
    table["position"] = table.index + 1
    return table


def make_training_data(season_files: List[str]) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Build (X_train, y_train) from a chronologically ordered list of seasons.
    For each adjacent pair (n → n+1), use season n stats as features and
    the position from season n+1 as the label.

    Also returns a feature matrix for the most recent season in the list
    (for predicting the next season). Promoted teams for 2025/26 that
    weren't in 2023/24 are assigned the bottom-three average from 2023/24.
    """
    summaries: Dict[str, pd.DataFrame] = {}
    for fpath in season_files:
        raw = pd.read_csv(fpath)
        parsed = parse_scores(raw)
        summaries[fpath] = aggregate_season(parsed)

    X_rows, y_rows = [], []
    files_sorted = season_files
    for i in range(len(files_sorted) - 1):
        prev_tbl = summaries[files_sorted[i]].copy().set_index("team")
        next_tbl = summaries[files_sorted[i + 1]].copy().set_index("team")

        bottom3 = prev_tbl.sort_values(
            ["points", "goal_diff", "goals_for"], ascending=[True, True, True]
        ).head(3)
        baseline = bottom3.mean().to_dict()

        for team, next_row in next_tbl.iterrows():
            if team in prev_tbl.index:
                feats = prev_tbl.loc[team][
                    ["points", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff"]
                ].to_dict()
            else:
                # promoted → use bottom-three average from previous season
                feats = {k: baseline[k] for k in
                         ["points", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff"]}
            X_rows.append(feats)
            y_rows.append(next_row["position"])

    X_train = pd.DataFrame(X_rows)
    y_train = pd.Series(y_rows, name="position")

    # Features for the most recent season (to predict 2025/26)
    last_tbl = summaries[files_sorted[-1]].copy().set_index("team")
    bottom3_last = last_tbl.sort_values(
        ["points", "goal_diff", "goals_for"], ascending=[True, True, True]
    ).head(3)
    baseline_last = bottom3_last.mean().to_dict()

    latest_rows = []
    latest_teams = last_tbl.index.tolist()

    # likely 2025/26 promoted clubs
    promoted = ["Leeds United", "Burnley", "Sunderland"]

    # include all teams from last_tbl
    for team in latest_teams:
        feats = last_tbl.loc[team][
            ["points", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff"]
        ].to_dict()
        latest_rows.append((team, feats))

    # add promoted teams if they weren't present
    for team in promoted:
        if team not in latest_teams:
            feats = {k: baseline_last[k] for k in
                     ["points", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff"]}
            latest_rows.append((team, feats))

    latest_features = pd.DataFrame(
        [feats for _, feats in latest_rows],
        index=[team for team, _ in latest_rows]
    )
    return X_train, y_train, latest_features


def train_model(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """
    Scale features and fit a RandomForest. Returns a scikit-learn Pipeline.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        ))
    ])
    pipe.fit(X, y)
    return pipe


def rank_table(model: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    """
    Convert class probabilities into expected finishing positions and return
    a sorted table. Lower expected position = better finish.
    """
    probas = model.predict_proba(features)
    classes = model.named_steps["rf"].classes_  # positions 1..20
    expected = probas.dot(classes)

    out = pd.DataFrame({
        "team": features.index,
        "expected_position": expected
    }).sort_values("expected_position").reset_index(drop=True)
    out["predicted_rank"] = out.index + 1
    return out[["predicted_rank", "team", "expected_position"]]


def main():
    # Season files oldest → newest
    base = os.path.dirname(__file__)
    season_files = [
        os.path.join(base, "eng1_2018-19.csv"),
        os.path.join(base, "eng1_2019-20.csv"),
        os.path.join(base, "eng1_2020-21.csv"),
        os.path.join(base, "eng1_2021-22.csv"),
        os.path.join(base, "eng1_2022-23.csv"),
        os.path.join(base, "eng1_2023-24.csv"),
    ]

    X_train, y_train, latest_features = make_training_data(season_files)
    model = train_model(X_train, y_train)

    preds = rank_table(model, latest_features)
    # Keep 20 clubs (PL size); we may have >20 if we include promoted extras.
    preds = preds.iloc[:20].copy()

    print("Predicted Premier League 2025/26 table (1 = champion):")
    for _, row in preds.iterrows():
        print(f"{int(row['predicted_rank'])}. {row['team']} (expected pos {row['expected_position']:.2f})")


if __name__ == "__main__":
    main()