import json
from pathlib import Path

import streamlit as st
from predict import predict

# Explain what the app predicts and what the user should enter.
st.title("Iris Flower Classification")
st.write(
    "This app predicts the species of an Iris flower "
    "(Setosa, Versicolor or Virginica). "
    "Enter the four measurements in centimeters and click Predict."
)

# Ranges (min, max) seen in the Iris training data.
# Any non-negative value can be entered; these ranges are only used
# to warn the user when a value is outside what the model learned from.
TRAINING_RANGES = {
    "Sepal length": (4.3, 7.9),
    "Sepal width": (2.0, 4.4),
    "Petal length": (1.0, 6.9),
    "Petal width": (0.1, 2.5),
}


def measurement_input(name, default):
    low, high = TRAINING_RANGES[name]
    return st.number_input(
        f"{name} (cm)",
        # Measurements cannot be negative; there is no upper limit.
        min_value=0.0,
        value=default,
        step=0.1,
        format="%.1f",
        help=f"Range in the training data: {low} - {high} cm",
    )


sepal_length = measurement_input("Sepal length", 5.1)
sepal_width = measurement_input("Sepal width", 3.5)
petal_length = measurement_input("Petal length", 1.4)
petal_width = measurement_input("Petal width", 0.2)

# Run the prediction when the button is clicked.
if st.button("Predict"):

    # Store the four measurements in the correct order.
    features = [sepal_length, sepal_width, petal_length, petal_width]

    # Warn about values outside the training ranges, but still predict.
    for (name, (low, high)), value in zip(TRAINING_RANGES.items(), features):
        if not low <= value <= high:
            st.warning(
                f"{name} = {value} cm is outside the training range "
                f"({low} - {high} cm). The prediction may be less reliable."
            )

    # Call the prediction function and get the species.
    species = predict(features)

    # Display the predicted species.
    st.success(f"Predicted species: {species}")

metadata = json.loads(Path(__file__).with_name("model_meta.json").read_text(encoding="utf-8"))
st.divider()
st.subheader("Model information")
st.write("Project version:", metadata["project_version"])
st.write("Best model:", metadata["best_model"])
st.write("MLflow run ID:", metadata["mlflow_run_id"])
st.write(f"Accuracy: {metadata['metrics']['accuracy']:.2%}")
st.link_button("Open MLflow UI", "http://127.0.0.1:5000")
st.caption("[MLflow via localhost](http://localhost:5000)")
