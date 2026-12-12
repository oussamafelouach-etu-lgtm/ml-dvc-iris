import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def main():
    config = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))["train"]
    data = pd.read_csv("data/iris_preprocessed.csv")
    features = data.drop(columns="target")
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        data["target"],
        test_size=config["test_size"],
        random_state=config["random_state"],
        stratify=data["target"],
    )
    model = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        random_state=config["random_state"],
    )
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    importances = [
        {"feature": feature, "importance": importance}
        for feature, importance in zip(features.columns, model.feature_importances_)
    ]
    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)
    joblib.dump(model, "models/random_forest.pkl")
    for name, values in (
        ("train_metrics", {"accuracy_test": accuracy}),
        ("feature_importances", importances),
    ):
        Path(f"metrics/{name}.json").write_bytes((json.dumps(values, indent=2) + "\n").encode("utf-8"))
    print(f"Accuracy (test): {accuracy:.4f}")


if __name__ == "__main__":
    main()
