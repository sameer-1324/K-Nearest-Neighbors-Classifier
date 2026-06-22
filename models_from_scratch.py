from __future__ import annotations

import numpy as np


class KNearestNeighborsClassifier:
    """
    K-Nearest Neighbors classifier implemented with NumPy only.

    KNN is a lazy learning algorithm:
    - fit() only stores the training data
    - predict() does the actual work by comparing test samples
      with all training samples

    This implementation uses Euclidean distance.
    """

    def __init__(self, k: int = 5) -> None:
        """
        Initialize the KNN classifier.

        Parameters
        ----------
        k:
            Number of nearest neighbors used for voting.
        """

        if k <= 0:
            raise ValueError("k must be greater than 0.")

        self.k = k
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "KNearestNeighborsClassifier":
        """
        Store the training data.

        Parameters
        ----------
        X:
            Training feature matrix with shape (n_samples, n_features).
        y:
            Training labels with shape (n_samples,).

        Returns
        -------
        self:
            The fitted classifier.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n_samples, n_features).")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array with shape (n_samples,).")

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of rows. "
                f"X has {X.shape[0]} rows, y has {y.shape[0]} rows."
            )

        if self.k > X.shape[0]:
            raise ValueError("k cannot be greater than the number of training samples.")

        self.X_train = X
        self.y_train = y

        return self

    def _euclidean_distances(self, x: np.ndarray) -> np.ndarray:
        """
        Calculate Euclidean distance from one test sample
        to every training sample.

        Parameters
        ----------
        x:
            One test sample with shape (n_features,).

        Returns
        -------
        np.ndarray
            Distances from x to every row in X_train.
        """

        if self.X_train is None:
            raise ValueError("Model has not been fitted yet.")

        differences = self.X_train - x
        squared_differences = differences ** 2
        summed_squared_differences = np.sum(squared_differences, axis=1)
        distances = np.sqrt(summed_squared_differences)

        return distances

    def _predict_one(self, x: np.ndarray) -> object:
        """
        Predict the class label for one sample.
        """

        if self.y_train is None:
            raise ValueError("Model has not been fitted yet.")

        distances = self._euclidean_distances(x)

        nearest_indices = np.argsort(distances)[: self.k]

        nearest_labels = self.y_train[nearest_indices]

        labels, counts = np.unique(nearest_labels, return_counts=True)

        most_common_index = np.argmax(counts)

        return labels[most_common_index]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for multiple samples.

        Parameters
        ----------
        X:
            Test feature matrix with shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predicted class labels.
        """

        if self.X_train is None or self.y_train is None:
            raise ValueError("Model has not been fitted yet.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array with shape (n_samples, n_features).")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} features, but model was trained with "
                f"{self.X_train.shape[1]} features."
            )

        predictions = [self._predict_one(x) for x in X]

        return np.array(predictions)