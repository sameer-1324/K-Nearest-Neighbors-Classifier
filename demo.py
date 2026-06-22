import numpy as np

from models_from_scratch import KNearestNeighborsClassifier


# Simple dataset with 2 features
# Feature 1: hours studied
# Feature 2: practice test score
X_train = np.array([
    [1, 40],
    [2, 45],
    [3, 50],
    [8, 85],
    [9, 90],
    [10, 95],
], dtype=float)

# 0 = fail, 1 = pass
y_train = np.array([0, 0, 0, 1, 1, 1])

X_test = np.array([
    [2, 48],
    [9, 88],
], dtype=float)

model = KNearestNeighborsClassifier(k=3)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Predictions:", predictions)