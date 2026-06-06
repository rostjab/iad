"""Спільні функції підготовки даних Titanic для практикуму 2."""
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = ["Fare", "Pclass", "Gender", "Age", "SibSp"]


def find_titanic_file(name: str = "titanic-train.csv") -> Path:
    lab3_dir = Path(__file__).parent
    for path in [lab3_dir / name, lab3_dir.parent / "data" / name]:
        if path.exists():
            return path
    raise FileNotFoundError(f"Не знайдено {name} у lab3/ або data/")


def load_titanic_raw() -> pd.DataFrame:
    df = pd.read_csv(find_titanic_file())
    if "Sex" in df.columns and "Gender" not in df.columns:
        df = df.rename(columns={"Sex": "Gender"})
    return df


def prepare_titanic(df: pd.DataFrame) -> pd.DataFrame:
    """Кодування Gender, imputation Age (як у методичці)."""
    data = df.copy()
    data["Gender"] = data["Gender"].apply(lambda x: 0 if x == "male" else 1)
    mean_age = data["Age"].mean()
    data["Age"] = data["Age"].fillna(mean_age)
    return data, mean_age
