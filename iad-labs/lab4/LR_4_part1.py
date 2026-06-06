"""Практикум 2, частина 1: створення класифікатора дерева рішень (Titanic)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree

from titanic_utils import FEATURE_COLUMNS, load_titanic_raw, prepare_titanic
ё
# --- Крок 1: завантаження ---
training = load_titanic_raw()
print("=== info() ===")
print(training.info())

print("\n=== Пропуски ===")
print(training.isnull().sum())
print("Пропусків Age:", int(training["Age"].isnull().sum()))

print("\n=== head() ===")
print(training.head())

# --- Крок 2: підготовка ---
training, mean_age = prepare_titanic(training)
print(f"\nСередній вік для fillna: {mean_age:.4f}")
print("Gender після кодування (0=male, 1=female):")
print(training[["Gender", "Age"]].head())
print("Пропусків Age після fillna:", int(training["Age"].isnull().sum()))

# --- Крок 3: навчання ---
y_target = training["Survived"].values
columns = FEATURE_COLUMNS
X_input = training[columns].values

clf_train = tree.DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf_train = clf_train.fit(X_input, y_target)

train_accuracy = clf_train.score(X_input, y_target)
print(f"\n=== Accuracy на навчальних даних: {train_accuracy:.4f} ({train_accuracy * 100:.2f}%) ===")

print("\n=== Feature importance ===")
for name, imp in zip(columns, clf_train.feature_importances_):
    print(f"  {name}: {imp:.4f}")

# --- Крок 4: візуалізація ---
out_dir = Path(__file__).parent

# Варіант 1: plot_tree (працює без системного Graphviz)
plt.figure(figsize=(18, 10))
tree.plot_tree(
    clf_train,
    feature_names=columns,
    class_names=["died", "survived"],
    filled=True,
    rounded=True,
    fontsize=9,
)
plt.title("Decision Tree — Titanic")
tree_png = out_dir / "titanic_tree.png"
plt.savefig(tree_png, dpi=120, bbox_inches="tight")
print(f"\nЗбережено: {tree_png}")
plt.show()

# Варіант 2: export_graphviz → .dot (якщо є graphviz у PATH: dot -Tpng titanic.dot -o titanic.png)
dot_path = out_dir / "titanic.dot"
tree.export_graphviz(
    clf_train,
    out_file=str(dot_path),
    feature_names=columns,
    class_names=["died", "survived"],
    filled=True,
    rounded=True,
)
print(f"Збережено: {dot_path}")
print("Для PNG: dot -Tpng titanic.dot -o titanic.png  (потрібен Graphviz)")

# Підказки для звіту (корінь дерева)
print("\n=== Інтерпретація (корінь дерева) ===")
print(f"Усього пасажирів у навчанні: {len(training)}")
print(f"Загинули (0): {(y_target == 0).sum()}, вижили (1): {(y_target == 1).sum()}")
males = (training["Gender"] == 0).sum()
females = (training["Gender"] == 1).sum()
print(f"Чоловіків (0): {males}, жінок (1): {females}")
