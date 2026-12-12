import json
from pathlib import Path
import shutil


def main():
    evaluation = Path("metrics/eval_metrics.json")
    best = Path("metrics/best_metrics.json")
    candidate = Path("models/random_forest.pkl")
    production = Path("models/production_model.pkl")
    current = json.loads(evaluation.read_bytes())["accuracy_full_data"]
    previous = json.loads(best.read_bytes())["best_accuracy_full_data"] if best.exists() else -1.0
    print(f"Accuracy actuelle: {current:.4f}")
    print(f"Meilleure accuracy precedente: {previous:.4f}")
    if current <= previous:
        if not production.is_file():
            raise FileNotFoundError(f"Restaurer le modele de production avec dvc pull: {production}")
        print("Accuracy non amelioree. Modele de production conserve.")
        return

    shutil.copyfile(candidate, production)
    record = {
        "best_accuracy_full_data": current,
        "source_eval_metrics": evaluation.as_posix(),
        "source_model": candidate.as_posix(),
    }
    best.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(f"Meilleur modele promu: {production}")


if __name__ == "__main__":
    main()
