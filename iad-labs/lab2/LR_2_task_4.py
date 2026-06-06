"""ЛР-2, завдання 2.4: порівняння 6 класифікаторів на income_data."""
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from income_utils import load_income_data

X, y, _, _ = load_income_data(max_datapoints=5000)
print(f"Дані income: X.shape = {X.shape}, класи: {y.sum()} / {len(y)}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

models = [
    ("LR", LogisticRegression(solver="liblinear", max_iter=1000)),
    ("LDA", LinearDiscriminantAnalysis()),
    ("KNN", KNeighborsClassifier()),
    ("CART", DecisionTreeClassifier(random_state=1)),
    ("NB", GaussianNB()),
    ("SVM", SVC(gamma="auto")),
]

results = []
names = []
print("\n=== 10-fold Stratified CV (accuracy) ===")
for name, model in models:
    kfold = StratifiedKFold(n_splits=10, random_state=1, shuffle=True)
    cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring="accuracy")
    results.append(cv_results)
    names.append(name)
    print("%s: %.4f (std %.4f)" % (name, cv_results.mean(), cv_results.std()))

plt.figure()
plt.boxplot(results, labels=names)
plt.title("Algorithm Comparison — Census Income")
plt.ylabel("Accuracy")
plt.show()

# Найкраща модель за CV — для детального звіту
best_name, best_model = max(
    zip(names, [m for _, m in models]),
    key=lambda item: results[names.index(item[0])].mean(),
)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print(f"\n=== Найкраща модель за CV: {best_name} ===")
print("Test Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification report:\n", classification_report(y_test, y_pred))

# Детальні метрики для всіх моделей на тесті
print("\n=== Усі моделі на тестовій вибірці ===")
for name, model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"{name}: accuracy = {acc:.4f} ({acc * 100:.2f}%)")
