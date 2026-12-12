import json
from pathlib import Path


def load(name):
    return json.loads(Path(f"metrics/{name}.json").read_bytes())


def main():
    train = load("train_metrics")
    evaluation = load("eval_metrics")
    best = load("best_metrics")
    lines = [
        "# Rapport CML - Pipeline Iris",
        "",
        f"- Accuracy test (jeu de test) : {train['accuracy_test']:.4f}",
        f"- Accuracy sur les données complètes : {evaluation['accuracy_full_data']:.4f}",
        f"- Meilleure accuracy retenue : {best['best_accuracy_full_data']:.4f}",
        "",
        "## Importance des variables",
        "",
        "| Variable | Importance |",
        "| --- | ---: |",
    ]
    for item in load("feature_importances"):
        lines.append(f"| {item['feature']} | {item['importance']:.4f} |")
    lines.extend([
        "", "## Métriques par classe", "",
        "| Classe | Précision | Rappel | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for item in load("class_metrics"):
        lines.append(
            f"| {item['class']} | {item['precision']:.3f} | {item['recall']:.3f} | "
            f"{item['f1']:.3f} | {item['support']} |"
        )
    report = Path("reports/cml_report.md")
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rapport CML genere: {report}")


if __name__ == "__main__":
    main()
