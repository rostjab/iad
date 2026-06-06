"""Спільні функції завантаження та кодування Census Income для ЛР-2."""
from pathlib import Path

import numpy as np
from sklearn import preprocessing

# Числові стовпці UCI Adult (індекси): age, fnlwgt, education-num,
# capital-gain, capital-loss, hours-per-week
NUMERIC_COLS = {0, 2, 4, 10, 11, 12}

INPUT_FILE_NAMES = ["income_data.txt", "income data.txt"]


def _find_data_file() -> Path:
    lab2_dir = Path(__file__).parent
    for name in INPUT_FILE_NAMES:
        path = lab2_dir / name
        if path.exists():
            return path
    for name in INPUT_FILE_NAMES:
        path = lab2_dir.parent / "data" / name
        if path.exists():
            return path
    raise FileNotFoundError(
        "Не знайдено income_data.txt. Покладіть файл у lab2/ або data/."
    )


def load_income_data(max_datapoints: int = 25000):
    """
    Завантажує income_data.txt, кодує категоріальні ознаки.

    Повертає:
        X, y, feature_encoders, income_label_encoder
    """
    path = _find_data_file()
    rows = []
    count_class1 = 0
    count_class2 = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if count_class1 >= max_datapoints and count_class2 >= max_datapoints:
                break
            if "?" in line:
                continue
            line = line.strip()
            if not line:
                continue
            data = line.split(", ")
            if len(data) != 15:
                continue
            label = data[-1]
            if label == "<=50K" and count_class1 < max_datapoints:
                rows.append(data)
                count_class1 += 1
            elif label == ">50K" and count_class2 < max_datapoints:
                rows.append(data)
                count_class2 += 1

    X_raw = np.array(rows)
    n_cols = X_raw.shape[1]
    X_encoded = np.empty(X_raw.shape, dtype=float)
    feature_encoders = {}
    income_label_encoder = None

    for i in range(n_cols):
        if i in NUMERIC_COLS:
            X_encoded[:, i] = X_raw[:, i].astype(float)
        else:
            le = preprocessing.LabelEncoder()
            X_encoded[:, i] = le.fit_transform(X_raw[:, i])
            if i < n_cols - 1:
                feature_encoders[i] = le
            else:
                income_label_encoder = le

    X = X_encoded[:, :-1].astype(int)
    y = X_encoded[:, -1].astype(int)
    return X, y, feature_encoders, income_label_encoder


def encode_test_point(input_data, feature_encoders):
    """Кодує тестову точку (14 ознак без мітки доходу)."""
    encoded = np.zeros(len(input_data), dtype=int)
    for i, item in enumerate(input_data):
        if i in NUMERIC_COLS:
            encoded[i] = int(item)
        else:
            encoded[i] = int(feature_encoders[i].transform([item])[0])
    return encoded
