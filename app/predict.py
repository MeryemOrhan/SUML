from pathlib import Path
import joblib
from sklearn.datasets import load_iris

# Locate the saved model file.
model_path = Path(__file__).resolve().parent.parent / "model.joblib"

# Load trained model
model = joblib.load(model_path)

# Get the Iris species names.
species_names = load_iris().target_names

# Define the prediction function.
def predict(features):

    # Predict the class using four measurements.
    predicted_class = model.predict([features])[0]

    # Return the predicted species name with a capital letter.
    return species_names[predicted_class].capitalize()
