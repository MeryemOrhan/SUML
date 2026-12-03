from predict import predict


def test_prediction_returns_valid_class():
    # Four valid Iris measurements in the training order:
    # sepal length, sepal width, petal length, petal width (cm).
    features = [5.1, 3.5, 1.4, 0.2]

    result = predict(features)

    # Our predict() returns a capitalized species name, not a class ID.
    assert result in {"Setosa", "Versicolor", "Virginica"}
