"""ЛР-2, завдання 2.1: класифікація доходу за допомогою LinearSVC."""
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsOneClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from income_utils import load_income_data, encode_test_point

# --- Завантаження та підготовка даних ---
X, y, feature_encoders, income_label_encoder = load_income_data(max_datapoints=25000)
print(f"Завантажено: X.shape = {X.shape}, класи: {np.bincount(y)}")

# --- LinearSVC ---
classifier = OneVsOneClassifier(LinearSVC(random_state=0, dual="auto", max_iter=5000))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)
classifier.fit(X_train, y_train)
y_test_pred = classifier.predict(X_test)

print("\n=== Метрики на тестовій вибірці (20%) ===")
print("Accuracy:  ", round(accuracy_score(y_test, y_test_pred) * 100, 2), "%")
print("Precision: ", round(precision_score(y_test, y_test_pred, average="weighted") * 100, 2), "%")
print("Recall:    ", round(recall_score(y_test, y_test_pred, average="weighted") * 100, 2), "%")
print("F1:        ", round(f1_score(y_test, y_test_pred, average="weighted") * 100, 2), "%")

f1_cv = cross_val_score(classifier, X, y, scoring="f1_weighted", cv=3)
print("\nF1 score (cross-validation, cv=3):", round(100 * f1_cv.mean(), 2), "%")

# --- Прогноз для тестової точки ---
input_data = [
    "37", "Private", "215646", "HS-grad", "9", "Never-married",
    "Handlers-cleaners", "Not-in-family", "White", "Male",
    "0", "0", "40", "United-States",
]
input_encoded = encode_test_point(input_data, feature_encoders)
predicted_class = classifier.predict(input_encoded.reshape(1, -1))
predicted_label = income_label_encoder.inverse_transform(predicted_class)[0]

print("\n=== Прогноз для тестової точки ===")
print("Вхідні дані:", input_data)
print("Прогнозований клас доходу:", predicted_label)
