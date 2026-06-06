"""ЛР-1, завдання 2.5: метрики якості класифікації."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

data_path = Path(__file__).parent / "data_metrics.csv"
if not data_path.exists():
    data_path = Path(__file__).parent.parent / "data" / "data_metrics.csv"

df = pd.read_csv(data_path)
print(df.head())

thresh = 0.5
df["predicted_RF"] = (df.model_RF >= thresh).astype("int")
df["predicted_LR"] = (df.model_LR >= thresh).astype("int")
print(df.head())


def find_TP(y_true, y_pred):
    return int(((y_true == 1) & (y_pred == 1)).sum())


def find_FN(y_true, y_pred):
    return int(((y_true == 1) & (y_pred == 0)).sum())


def find_FP(y_true, y_pred):
    return int(((y_true == 0) & (y_pred == 1)).sum())


def find_TN(y_true, y_pred):
    return int(((y_true == 0) & (y_pred == 0)).sum())


def find_conf_matrix_values(y_true, y_pred):
    return find_TP(y_true, y_pred), find_FN(y_true, y_pred), find_FP(y_true, y_pred), find_TN(y_true, y_pred)


def berezovskiy_confusion_matrix(y_true, y_pred):
    tp, fn, fp, tn = find_conf_matrix_values(y_true, y_pred)
    return np.array([[tn, fp], [fn, tp]])


print("TP:", find_TP(df.actual_label.values, df.predicted_RF.values))
print("FN:", find_FN(df.actual_label.values, df.predicted_RF.values))
print("FP:", find_FP(df.actual_label.values, df.predicted_RF.values))
print("TN:", find_TN(df.actual_label.values, df.predicted_RF.values))

assert np.array_equal(
    berezovskiy_confusion_matrix(df.actual_label.values, df.predicted_RF.values),
    confusion_matrix(df.actual_label.values, df.predicted_RF.values),
), "berezovskiy_confusion_matrix() is not correct for RF"
assert np.array_equal(
    berezovskiy_confusion_matrix(df.actual_label.values, df.predicted_LR.values),
    confusion_matrix(df.actual_label.values, df.predicted_LR.values),
), "berezovskiy_confusion_matrix() is not correct for LR"


def berezovskiy_accuracy_score(y_true, y_pred):
    tp, fn, fp, tn = find_conf_matrix_values(y_true, y_pred)
    return (tp + tn) / (tp + tn + fp + fn)


def berezovskiy_recall_score(y_true, y_pred):
    tp, fn, fp, tn = find_conf_matrix_values(y_true, y_pred)
    return tp / (tp + fn)


def berezovskiy_precision_score(y_true, y_pred):
    tp, fn, fp, tn = find_conf_matrix_values(y_true, y_pred)
    return tp / (tp + fp)


def berezovskiy_f1_score(y_true, y_pred):
    recall = berezovskiy_recall_score(y_true, y_pred)
    precision = berezovskiy_precision_score(y_true, y_pred)
    return 2 * recall * precision / (recall + precision)


assert berezovskiy_accuracy_score(df.actual_label.values, df.predicted_RF.values) == accuracy_score(
    df.actual_label.values, df.predicted_RF.values
)
assert berezovskiy_accuracy_score(df.actual_label.values, df.predicted_LR.values) == accuracy_score(
    df.actual_label.values, df.predicted_LR.values
)
assert berezovskiy_recall_score(df.actual_label.values, df.predicted_RF.values) == recall_score(
    df.actual_label.values, df.predicted_RF.values
)
assert berezovskiy_recall_score(df.actual_label.values, df.predicted_LR.values) == recall_score(
    df.actual_label.values, df.predicted_LR.values
)
assert berezovskiy_precision_score(df.actual_label.values, df.predicted_RF.values) == precision_score(
    df.actual_label.values, df.predicted_RF.values
)
assert berezovskiy_precision_score(df.actual_label.values, df.predicted_LR.values) == precision_score(
    df.actual_label.values, df.predicted_LR.values
)
assert np.isclose(
    berezovskiy_f1_score(df.actual_label.values, df.predicted_RF.values),
    f1_score(df.actual_label.values, df.predicted_RF.values),
)
assert np.isclose(
    berezovskiy_f1_score(df.actual_label.values, df.predicted_LR.values),
    f1_score(df.actual_label.values, df.predicted_LR.values),
)

print("Accuracy RF: %.3f" % berezovskiy_accuracy_score(df.actual_label.values, df.predicted_RF.values))
print("Accuracy LR: %.3f" % berezovskiy_accuracy_score(df.actual_label.values, df.predicted_LR.values))
print("Recall RF: %.3f" % berezovskiy_recall_score(df.actual_label.values, df.predicted_RF.values))
print("Recall LR: %.3f" % berezovskiy_recall_score(df.actual_label.values, df.predicted_LR.values))
print("Precision RF: %.3f" % berezovskiy_precision_score(df.actual_label.values, df.predicted_RF.values))
print("Precision LR: %.3f" % berezovskiy_precision_score(df.actual_label.values, df.predicted_LR.values))
print("F1 RF: %.3f" % berezovskiy_f1_score(df.actual_label.values, df.predicted_RF.values))
print("F1 LR: %.3f" % berezovskiy_f1_score(df.actual_label.values, df.predicted_LR.values))

print("\nscores with threshold = 0.5")
print("Accuracy RF: %.3f" % berezovskiy_accuracy_score(df.actual_label.values, df.predicted_RF.values))
print("Recall RF: %.3f" % berezovskiy_recall_score(df.actual_label.values, df.predicted_RF.values))
print("Precision RF: %.3f" % berezovskiy_precision_score(df.actual_label.values, df.predicted_RF.values))
print("F1 RF: %.3f" % berezovskiy_f1_score(df.actual_label.values, df.predicted_RF.values))

print("\nscores with threshold = 0.25")
pred_rf_025 = (df.model_RF >= 0.25).astype("int").values
print("Accuracy RF: %.3f" % berezovskiy_accuracy_score(df.actual_label.values, pred_rf_025))
print("Recall RF: %.3f" % berezovskiy_recall_score(df.actual_label.values, pred_rf_025))
print("Precision RF: %.3f" % berezovskiy_precision_score(df.actual_label.values, pred_rf_025))
print("F1 RF: %.3f" % berezovskiy_f1_score(df.actual_label.values, pred_rf_025))

fpr_RF, tpr_RF, _ = roc_curve(df.actual_label.values, df.model_RF.values)
fpr_LR, tpr_LR, _ = roc_curve(df.actual_label.values, df.model_LR.values)

auc_RF = roc_auc_score(df.actual_label.values, df.model_RF.values)
auc_LR = roc_auc_score(df.actual_label.values, df.model_LR.values)
print("AUC RF:%.3f" % auc_RF)
print("AUC LR:%.3f" % auc_LR)

plt.figure()
plt.plot(fpr_RF, tpr_RF, "r-", label="RF AUC: %.3f" % auc_RF)
plt.plot(fpr_LR, tpr_LR, "b-", label="LR AUC: %.3f" % auc_LR)
plt.plot([0, 1], [0, 1], "k-", label="random")
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], "g-", label="perfect")
plt.legend()
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.savefig(Path(__file__).parent.parent / "reports" / "lab1_roc_curve.png", dpi=120, bbox_inches="tight")
plt.show()
