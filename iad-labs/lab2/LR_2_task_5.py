"""ЛР-2, завдання 2.5: RidgeClassifier на Iris."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import confusion_matrix

iris = load_iris()
X, y = iris.data, iris.target

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=0)

clf = RidgeClassifier(tol=1e-2, solver="sag", random_state=0)
clf.fit(Xtrain, ytrain)
ypred = clf.predict(Xtest)

print("Accuracy:", np.round(metrics.accuracy_score(ytest, ypred), 4))
print("Precision:", np.round(metrics.precision_score(ytest, ypred, average="weighted"), 4))
print("Recall:", np.round(metrics.recall_score(ytest, ypred, average="weighted"), 4))
print("F1 Score:", np.round(metrics.f1_score(ytest, ypred, average="weighted"), 4))
print("Cohen Kappa Score:", np.round(metrics.cohen_kappa_score(ytest, ypred), 4))
print("Matthews Corrcoef:", np.round(metrics.matthews_corrcoef(ytest, ypred), 4))
print("\n\t\tClassification Report:\n", metrics.classification_report(ytest, ypred))

mat = confusion_matrix(ytest, ypred)
sns.set()
plt.figure(figsize=(6, 5))
sns.heatmap(mat.T, square=True, annot=True, fmt="d", cbar=False)
plt.xlabel("true label")
plt.ylabel("predicted label")
plt.title("Ridge Classifier — Confusion Matrix")

out_path = Path(__file__).parent / "Confusion.jpg"
plt.savefig(out_path, dpi=120, bbox_inches="tight")
print(f"\nЗбережено: {out_path}")
plt.show()
