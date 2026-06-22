## K-Nearest Neighbors Classifier

This project implements a K-Nearest Neighbors classifier from scratch using NumPy only.

KNN is a supervised machine learning algorithm used for classification.

Unlike models such as linear regression or logistic regression, KNN does not learn weights during training. Instead, the `fit()` method stores the training data.

During prediction, the algorithm:

1. Calculates the distance from the test sample to every training sample
2. Sorts the distances
3. Selects the k nearest training samples
4. Looks at their labels
5. Predicts the most common label

This implementation uses Euclidean distance:

distance = sqrt(sum((x_train - x_test)^2))

KNN is called a lazy learning algorithm because most of the computation happens during prediction, not training.

### Choosing k

A small k can make the model sensitive to noise.

A large k can make the model smoother but may ignore local patterns.

### Importance of scaling

KNN depends on distance, so features should usually be scaled.

For example, if income ranges from 0 to 100,000 and age ranges from 0 to 100, income may dominate the distance calculation.