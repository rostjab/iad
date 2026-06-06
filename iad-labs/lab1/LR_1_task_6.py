"""ЛР-1, завдання 2.6: SVM vs Naive Bayes."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

input_file = Path(__file__).parent / "data_multivar_nb.txt"
if not input_file.exists():
    input_file = Path(__file__).parent.parent / "data" / "data_multivar_nb.txt"

data = np.loadtxt(input_file, delimiter=",")
X, y = data[:, :-1], data[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=3)

classifiers = {
    "Naive Bayes": GaussianNB(),
    "SVM": SVC(kernel="rbf", gamma="scale"),
}

num_folds = 3
metrics = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]

print("=== Cross-validation (full dataset) ===")
for name, clf in classifiers.items():
    print(f"\n{name}:")
    for metric in metrics:
        scores = cross_val_score(clf, X, y, scoring=metric, cv=num_folds)
        print(f"  {metric}: {round(100 * scores.mean(), 2)}%")

print("\n=== Test set evaluation ===")
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accuracy = 100.0 * (y_test == y_pred).sum() / X_test.shape[0]
    print(f"{name} test accuracy: {round(accuracy, 2)}%")
