import numpy as np
import pytest

from models_from_scratch import KNearestNeighborsClassifier


def test_knn_predicts_simple_binary_classes() -> None:
    X_train = np.array([
        [1, 40],
        [2, 45],
        [3, 50],
        [8, 85],
        [9, 90],
        [10, 95],
    ], dtype=float)

    y_train = np.array([0, 0, 0, 1, 1, 1])

    X_test = np.array([
        [2, 48],
        [9, 88],
    ], dtype=float)

    model = KNearestNeighborsClassifier(k=3)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert np.array_equal(predictions, np.array([0, 1]))


def test_knn_predicts_string_labels() -> None:
    X_train = np.array([
        [1],
        [2],
        [9],
        [10],
    ], dtype=float)

    y_train = np.array(["low", "low", "high", "high"])

    X_test = np.array([
        [1.5],
        [9.5],
    ], dtype=float)

    model = KNearestNeighborsClassifier(k=1)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert np.array_equal(predictions, np.array(["low", "high"]))


def test_knn_predict_before_fit_raises_error() -> None:
    X_test = np.array([[1, 2]], dtype=float)

    model = KNearestNeighborsClassifier(k=3)

    with pytest.raises(ValueError, match="Model has not been fitted"):
        model.predict(X_test)


def test_knn_raises_error_for_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be greater than 0"):
        KNearestNeighborsClassifier(k=0)


def test_knn_raises_error_when_k_greater_than_training_samples() -> None:
    X_train = np.array([[1], [2]], dtype=float)
    y_train = np.array([0, 1])

    model = KNearestNeighborsClassifier(k=3)

    with pytest.raises(ValueError, match="k cannot be greater"):
        model.fit(X_train, y_train)


def test_knn_raises_error_for_shape_mismatch_between_X_and_y() -> None:
    X_train = np.array([[1], [2], [3]], dtype=float)
    y_train = np.array([0, 1])

    model = KNearestNeighborsClassifier(k=1)

    with pytest.raises(ValueError, match="same number of rows"):
        model.fit(X_train, y_train)


def test_knn_raises_error_for_wrong_number_of_features_at_prediction() -> None:
    X_train = np.array([
        [1, 2],
        [3, 4],
    ], dtype=float)

    y_train = np.array([0, 1])

    X_test = np.array([
        [1, 2, 3],
    ], dtype=float)

    model = KNearestNeighborsClassifier(k=1)
    model.fit(X_train, y_train)

    with pytest.raises(ValueError, match="features"):
        model.predict(X_test)