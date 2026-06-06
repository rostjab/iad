"""Практикум 2, частина 2: застосування та оцінка дерева рішень (Titanic)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

from titanic_utils import FEATURE_COLUMNS, load_titanic_raw, prepare_titanic

out_dir = Path(__file__).parent
columns = FEATURE_COLUMNS

# --- Підготовка all_data та testing (з titanic-train, якщо немає окремих файлів) ---
raw = load_titanic_raw()
all_data_raw = raw[["Survived", "Fare", "Pclass", "Gender", "Age", "SibSp", "Name"]].copy()
all_data, _ = prepare_titanic(all_data_raw)

# 40% як "testing" без мітки Survived (імітація titanic-test.csv)
train_idx, test_idx = train_test_split(
    all_data.index, test_size=0.4, random_state=0
)
testing = all_data.loc[test_idx].drop(columns=["Survived"]).reset_index(drop=True)
testing_raw_names = raw.loc[test_idx, "Name"].reset_index(drop=True)
testing["Name"] = testing_raw_names

print("=== Частина 2, крок 5: testing ===")
print(f"Записів у testing: {len(testing)}")
print(testing.info())
print(testing.head())

# --- Крок 6: навчена модель на повному training, прогноз на testing ---
training_full, _ = prepare_titanic(raw)
X_train_full = training_full[columns].values
y_train_full = training_full["Survived"].values

clf_train = tree.DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf_train.fit(X_train_full, y_train_full)

X_test_input = testing[columns].values
target_labels = clf_train.predict(X_test_input)
target_labels_df = pd.DataFrame({"Est_Survival": target_labels, "Name": testing["Name"]})

print("\n=== Прогнози (перші 10) ===")
print(target_labels_df.head(10))

# Порівняння з істинними мітками через merge по Name
truth = all_data_raw.loc[test_idx, ["Name", "Survived"]].reset_index(drop=True)
testing_results = pd.merge(target_labels_df, truth, on="Name")
acc = np.sum(testing_results["Est_Survival"] == testing_results["Survived"]) / len(testing_results)
print(f"\nAccuracy прогнозу на testing (40% hold-out): {acc:.4f} ({acc * 100:.2f}%)")

# --- Крок 7–9: train_test_split + оцінка (як у методичці) ---
print("\n=== Крок 7–9: train_test_split (40% test) ===")
all_data_eval, _ = prepare_titanic(
    raw[["Survived", "Fare", "Pclass", "Gender", "Age", "SibSp"]]
)
print(all_data_eval.info())

X = all_data_eval[columns].values
y = all_data_eval["Survived"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.40, random_state=0
)

clf = tree.DecisionTreeClassifier(criterion="entropy", max_depth=3)
clf.fit(X_train, y_train)

train_score = clf.score(X_train, y_train)
test_score = clf.score(X_test, y_test)
print(f"Training score = {train_score:.4f}  Testing score = {test_score:.4f}")

y_pred = clf.predict(X_test)
print("\nConfusion matrix (test):")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report (test):")
print(classification_report(y_test, y_pred, target_names=["died", "survived"]))

print("\n=== Feature importance (фінальна модель) ===")
for name, imp in zip(columns, clf.feature_importances_):
    print(f"  {name}: {imp:.4f}")
