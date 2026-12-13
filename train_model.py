import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

APP = Path(__file__).resolve().parent / "app"
VERSION = "v1.0.0"


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("iris-model-zoo")
    iris = load_iris()
    X_train, X_val, y_train, y_val = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
    )
    candidates = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    results = []
    for name, model in candidates.items():
        with mlflow.start_run(run_name=name) as run, TemporaryDirectory() as tmp:
            mlflow.set_tags({"project_version": VERSION, "model_name": name})
            mlflow.log_params({"model_name": name, "split_seed": 42, "test_size": 0.2,
                               "stratified": True, **model.get_params()})
            model.fit(X_train, y_train)
            pred = model.predict(X_val)
            metrics = {
                "accuracy": accuracy_score(y_val, pred),
                "f1_macro": f1_score(y_val, pred, average="macro"),
                "precision_macro": precision_score(y_val, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_val, pred, average="macro", zero_division=0),
                "roc_auc": roc_auc_score(y_val, model.predict_proba(X_val), multi_class="ovr"),
            }
            mlflow.log_metrics(metrics)
            display = ConfusionMatrixDisplay.from_predictions(
                y_val, pred, display_labels=iris.target_names, cmap="Blues"
            )
            display.figure_.savefig(Path(tmp) / "confusion_matrix.png", bbox_inches="tight")
            plt.close(display.figure_)
            report = classification_report(y_val, pred, target_names=iris.target_names, zero_division=0)
            (Path(tmp) / "classification_report.txt").write_text(report, encoding="utf-8")
            joblib.dump(model, Path(tmp) / "model.joblib")
            mlflow.log_artifacts(tmp)
            logged = mlflow.sklearn.log_model(model, name="model", input_example=X_train[:2])
            results.append((model, logged.model_uri, {
                "best_model": name, "metrics": metrics,
                "mlflow_run_id": run.info.run_id, "project_version": VERSION,
            }))
            print(f"{name}: F1-macro = {metrics['f1_macro']:.4f}")

    # In a tie, max keeps the first model in the candidate order.
    winner, uri, meta = max(results, key=lambda result: result[2]["metrics"]["f1_macro"])
    registered = mlflow.register_model(uri, "IrisModel")
    meta["registry_version"] = registered.version
    joblib.dump(winner, APP / "model.joblib")
    (APP / "model_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Best model: {meta['best_model']} | F1-macro: {meta['metrics']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
