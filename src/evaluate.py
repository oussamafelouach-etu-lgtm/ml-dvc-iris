import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def main():
    data = pd.read_csv("data/iris_preprocessed.csv")
    actual = data["target"]
    model = joblib.load("models/random_forest.pkl")
    predicted = model.predict(data.drop(columns="target"))
    labels = model.classes_
    scores = precision_recall_fscore_support(actual, predicted, labels=labels, zero_division=0)
    accuracy = accuracy_score(actual, predicted)
    classes = [
        {"class": int(label), "precision": float(precision), "recall": float(recall),
         "f1": float(f1), "support": int(support)}
        for label, precision, recall, f1, support in zip(labels, *scores)
    ]
    for name, values in (
        ("eval_metrics", {"accuracy_full_data": accuracy}),
        ("class_metrics", classes),
    ):
        Path(f"metrics/{name}.json").write_bytes((json.dumps(values, indent=2) + "\n").encode("utf-8"))
    pd.DataFrame({"actual": actual, "predicted": predicted}).to_csv(
        "metrics/confusion_matrix.csv", index=False, lineterminator="\n"
    )
    print(f"Accuracy (donnees completes): {accuracy:.4f}")


if __name__ == "__main__":
    main()
