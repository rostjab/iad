"""ЛР-2, завдання 2.3: класифікація сортів ірису — EDA та порівняння 6 алгоритмів."""
from pathlib import Path

import numpy as np
from pandas import read_csv
from pandas.plotting import scatter_matrix
from matplotlib import pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

# --- КРОК 1: завантаження через sklearn ---
iris_dataset = load_iris()
print("Ключі iris_dataset:\n", iris_dataset.keys())
print("\nОпис (початок):\n", iris_dataset["DESCR"][:300], "\n...")
print("\nНазви відповідей:", iris_dataset["target_names"])
print("Назви ознак:\n", iris_dataset["feature_names"])
print("Тип data:", type(iris_dataset["data"]))
print("Форма data:", iris_dataset["data"].shape)
print("Перші 5 прикладів:\n", iris_dataset["data"][:5])
print("Мітки (перші 10):", iris_dataset["target"][:10])

# --- Завантаження через pandas (UCI / локальний файл) ---
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/iris.csv"
names = ["sepal-length", "sepal-width", "petal-length", "petal-width", "class"]
local_paths = [
    Path(__file__).parent / "iris.csv",
    Path(__file__).parent.parent / "data" / "iris.csv",
]
dataset = None
for p in local_paths:
    if p.exists():
        dataset = read_csv(p, names=names)
        break
if dataset is None:
    try:
        dataset = read_csv(url, names=names)
    except Exception:
        import pandas as pd
        iris = load_iris()
        dataset = pd.DataFrame(iris.data, columns=names[:-1])
        dataset["class"] = [iris.target_names[t] for t in iris.target]

print("\n=== Pandas dataset ===")
print("shape:", dataset.shape)
print(dataset.head(10))
print("\ndescribe:\n", dataset.describe())
print("\ngroupby class:\n", dataset.groupby("class").size())

# --- КРОК 2: візуалізація ---
dataset.plot(kind="box", subplots=True, layout=(2, 2), sharex=False, sharey=False)
plt.suptitle("Boxplot — Iris")
plt.tight_layout()
plt.show()

dataset.hist()
plt.suptitle("Histogram — Iris")
plt.tight_layout()
plt.show()

scatter_matrix(dataset)
plt.suptitle("Scatter matrix — Iris")
plt.tight_layout()
plt.show()

# --- КРОК 3: train/test split ---
array = dataset.values
X = array[:, 0:4].astype(float)
y_raw = array[:, 4]

# Мітки з CSV — рядки; sklearn потребує числа
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

X_train, X_validation, Y_train, Y_validation = train_test_split(
    X, y, test_size=0.20, random_state=1
)
print(f"\nTrain: {X_train.shape}, Validation: {X_validation.shape}")

# --- КРОК 4: порівняння 6 алгоритмів ---
models = []
models.append(("LR", LogisticRegression(solver="lbfgs", max_iter=1000)))
models.append(("LDA", LinearDiscriminantAnalysis()))
models.append(("KNN", KNeighborsClassifier()))
models.append(("CART", DecisionTreeClassifier()))
models.append(("NB", GaussianNB()))
models.append(("SVM", SVC(gamma="auto")))

results = []
names = []

print("\n=== 10-fold Stratified CV (accuracy) ===")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, Y_train, cv=kfold, scoring="accuracy")
    results.append(cv_results)
    names.append(name)
    print("%s: %f (%f)" % (name, cv_results.mean(), cv_results.std()))

plt.figure()
plt.boxplot(results, tick_labels=names)
plt.title("Algorithm Comparison — Iris")
plt.ylabel("Accuracy")
plt.show()

# --- КРОК 6–7: SVM на validation ---
model = SVC(gamma="auto")
model.fit(X_train, Y_train)
predictions = model.predict(X_validation)

print("\n=== SVM на контрольній вибірці ===")
print("Accuracy:", accuracy_score(Y_validation, predictions))
print("Confusion matrix:\n", confusion_matrix(Y_validation, predictions))
print("Classification report:\n", classification_report(Y_validation, predictions))

# --- КРОК 8: прогноз для нової квітки ---
X_new = np.array([[5.0, 2.9, 1.0, 0.2]])
print("\n=== Прогноз для нової квітки ===")
print("Форма X_new:", X_new.shape)
prediction = model.predict(X_new)
print("Прогноз (число):", prediction[0])
print("Сорт:", label_encoder.inverse_transform(prediction)[0])
