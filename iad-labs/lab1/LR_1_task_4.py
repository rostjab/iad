"""ЛР-1, завдання 2.4: наївний байєсівський класифікатор."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from utilities import visualize_classifier

input_file = Path(__file__).parent / "data_multivar_nb.txt"
if not input_file.exists():
    input_file = Path(__file__).parent.parent / "data" / "data_multivar_nb.txt"

data = np.loadtxt(input_file, delimiter=",")
X, y = data[:, :-1], data[:, -1]

classifier = GaussianNB()
classifier.fit(X, y)

y_pred = classifier.predict(X)
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier =", round(accuracy, 2), "%")

visualize_classifier(classifier, X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)

accuracy = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
print("Accuracy of the new classifier =", round(accuracy, 2), "%")

visualize_classifier(classifier_new, X_test, y_test)

num_folds = 3
for name, scoring in [
    ("Accuracy", "accuracy"),
    ("Precision", "precision_weighted"),
    ("Recall", "recall_weighted"),
    ("F1", "f1_weighted"),
]:
    values = cross_val_score(classifier, X, y, scoring=scoring, cv=num_folds)
    print(f"{name}: {round(100 * values.mean(), 2)}%")
