"""Допоміжні функції для завдань 2.2 (kernel SVM)."""
import time
from typing import Optional

from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from income_utils import load_income_data

# Poly degree=8 дуже повільний — 800 на клас (~1–3 хв на CPU)
# RBF/sigmoid можна 1500 на клас
DEFAULT_MAX_PER_CLASS = {"poly": 800, "rbf": 1500, "sigmoid": 1500}


def run_kernel_svm(kernel: str, degree: int = 3, max_per_class: Optional[int] = None):
    if max_per_class is None:
        max_per_class = DEFAULT_MAX_PER_CLASS.get(kernel, 1000)

    print(f"Завантаження даних (max {max_per_class} на клас)...")
    X, y, _, _ = load_income_data(max_datapoints=max_per_class)
    print(f"Дані: X.shape = {X.shape}")

    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=5
    )

    params = {"kernel": kernel, "gamma": "scale", "cache_size": 1000}
    if kernel == "poly":
        params["degree"] = degree

    classifier = SVC(**params)

    print(f"Навчання SVC({kernel})...")
    t0 = time.time()
    classifier.fit(X_train, y_train)
    print(f"Навчання завершено за {time.time() - t0:.1f} с")

    y_pred = classifier.predict(X_test)
    title = f"SVM {kernel}" + (f" (degree={degree})" if kernel == "poly" else "")

    print(f"\n=== {title} — тестова вибірка (20%) ===")
    print("Accuracy:  ", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("Precision: ", round(precision_score(y_test, y_pred, average="weighted") * 100, 2), "%")
    print("Recall:    ", round(recall_score(y_test, y_pred, average="weighted") * 100, 2), "%")
    print("F1:        ", round(f1_score(y_test, y_pred, average="weighted") * 100, 2), "%")

    print("\nCross-validation (cv=3, лише train-частина):")
    t0 = time.time()
    for name, scoring in [
        ("Accuracy", "accuracy"),
        ("Precision", "precision_weighted"),
        ("Recall", "recall_weighted"),
        ("F1", "f1_weighted"),
    ]:
        scores = cross_val_score(classifier, X_train, y_train, scoring=scoring, cv=3)
        print(f"  {name}: {round(100 * scores.mean(), 2)}%")
    print(f"CV завершено за {time.time() - t0:.1f} с")
