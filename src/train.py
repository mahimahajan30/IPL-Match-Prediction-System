from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocess import build_feature_dataframe, load_data, split_features_target


def make_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_pipeline(model_name: str) -> Pipeline:
    transformer = ColumnTransformer(
        transformers=[
            ("cat", make_encoder(), ["batting_team", "bowling_team", "city"]),
        ],
        remainder="passthrough",
    )

    if model_name == "logistic":
        model = LogisticRegression(max_iter=1000, solver="liblinear")
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError("model_name must be either 'logistic' or 'random_forest'")

    return Pipeline(
        steps=[
            ("preprocess", transformer),
            ("model", model),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IPL match prediction model.")
    parser.add_argument("--matches", default="data/raw/matches.csv", help="Path to matches.csv")
    parser.add_argument("--deliveries", default="data/raw/deliveries.csv", help="Path to deliveries.csv")
    parser.add_argument("--model", default="logistic", choices=["logistic", "random_forest"])
    parser.add_argument("--output-model", default="models/pipe.pkl", help="Where to save the trained pipeline")
    parser.add_argument("--metrics-output", default="outputs/metrics.json", help="Where to save evaluation metrics")
    args = parser.parse_args()

    matches, deliveries = load_data(args.matches, args.deliveries)
    final_df = build_feature_dataframe(matches, deliveries)
    X, y = split_features_target(final_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline(args.model)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    Path(args.output_model).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_model, "wb") as f:
        pickle.dump(pipe, f)

    Path(args.metrics_output).parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": args.model,
        "accuracy": accuracy,
        "num_rows": int(final_df.shape[0]),
        "num_train_rows": int(X_train.shape[0]),
        "num_test_rows": int(X_test.shape[0]),
        "classification_report": report,
        "example_positive_probs_head": [round(float(x), 4) for x in y_prob[:5]],
    }
    with open(args.metrics_output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Training complete. Accuracy: {accuracy:.4f}")
    print(f"Saved model to: {args.output_model}")
    print(f"Saved metrics to: {args.metrics_output}")


if __name__ == "__main__":
    main()