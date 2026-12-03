from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


def main():

    iris = load_iris()

    X = iris.data
    y = iris.target

    print("=== Dataset Information ===")
    print("Number of samples:", X.shape[0])
    print("Number of features:", X.shape[1])
    print("Feature names:", iris.feature_names)
    print("Class names:", iris.target_names)

    print("\nFirst sample features:", X[0])
    print("First sample class:", iris.target_names[y[0]])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\n=== Train/Test Split ===")
    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    print("\nModel trained successfully.")

    y_pred = model.predict(X_test)

    print("\n=== First 10 Predictions ===")
    for actual, predicted in zip(y_test[:10], y_pred[:10]):
        print(
            f"Actual: {iris.target_names[actual]:12} | "
            f"Predicted: {iris.target_names[predicted]}"
        )

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2]
    )

    correct = int(np.sum(y_test == y_pred))
    incorrect = len(y_test) - correct

    print("\n=== Model Evaluation ===")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy:.2%})")
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)

    print("\nConfusion Matrix:")
    print("Class order:", ", ".join(iris.target_names))
    print("Rows = actual classes; columns = predicted classes")
    print(cm)

    for actual in range(len(iris.target_names)):
        for predicted in range(len(iris.target_names)):
            if actual != predicted and cm[actual, predicted] > 0:
                print(
                    f"{cm[actual, predicted]} sample(s): "
                    f"{iris.target_names[actual]} predicted as "
                    f"{iris.target_names[predicted]}"
                )

    model_path = Path(__file__).resolve().parent / "model.joblib"
    joblib.dump(model, model_path)

    print("\n=== Save Model ===")
    print("Model saved to:", model_path)
    print("File exists:", model_path.is_file())

    loaded_model = joblib.load(model_path)
    loaded_predictions = loaded_model.predict(X_test)
    loaded_accuracy = accuracy_score(y_test, loaded_predictions)

    print("\n=== Loaded Model Evaluation ===")
    print(f"Original model accuracy: {accuracy:.4f}")
    print(f"Loaded model accuracy:   {loaded_accuracy:.4f}")
    print(
        "Predictions are identical:",
        np.array_equal(y_pred, loaded_predictions)
    )


if __name__ == "__main__":
    main()
