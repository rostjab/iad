import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV, train_test_split
from sklearn.linear_model import Ridge

pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 120)

# ── Завантаження та підготовка датасету ──────────────────────────────────────
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/autos/imports-85.data"

columns = [
    "symboling", "normalized-losses", "make", "fuel-type", "aspiration",
    "num-of-doors", "body-style", "drive-wheels", "engine-location",
    "wheel-base", "length", "width", "height", "curb-weight", "engine-type",
    "num-of-cylinders", "engine-size", "fuel-system", "bore", "stroke",
    "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg", "price"
]

df = pd.read_csv(url, names=columns, na_values="?")

df = df[["engine-size", "horsepower", "curb-weight", "highway-mpg",
         "normalized-losses", "symboling", "price"]].dropna().astype(float)

print(f"Розмір датасету: {len(df)} записів, {df.shape[1]} стовпців")
df.head()

lm1 = LinearRegression()
X1 = df[["engine-size"]]
Y  = df["price"]

lm1.fit(X1, Y)
Y_pred1 = lm1.predict(X1)

r2_slr  = r2_score(Y, Y_pred1)
mse_slr = mean_squared_error(Y, Y_pred1)

print("Проста лінійна регресія (engine-size → price)")
print(f"  Вільний член (intercept): {lm1.intercept_:.4f}")
print(f"  Коефіцієнт (slope)      : {lm1.coef_[0]:.4f}")
print(f"  R²                      : {r2_slr:.4f}")
print(f"  MSE                     : {mse_slr:.2f}")

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.regplot(x="engine-size", y="price", data=df, color="steelblue")
plt.title("Графік регресії: engine-size vs price")
plt.xlabel("Об'єм двигуна (engine-size)")
plt.ylabel("Ціна (price)")

plt.subplot(1, 2, 2)
sns.residplot(x=df["engine-size"], y=df["price"], lowess=True, color="tomato")
plt.title("Графік залишків: engine-size vs price")
plt.xlabel("Об'єм двигуна (engine-size)")
plt.ylabel("Залишки")

plt.tight_layout()
plt.show()

print(f"\nВисновок: R² ≈ {r2_slr:.3f} — модель пояснює ~{r2_slr * 100:.1f}% дисперсії ціни.")
print("Нелінійний характер залишків свідчить, що зв'язок не є суто лінійним.")

lm2 = LinearRegression()
X2 = df[["normalized-losses", "highway-mpg"]]

lm2.fit(X2, Y)
Y_pred2 = lm2.predict(X2)

r2_mlr  = r2_score(Y, Y_pred2)
mse_mlr = mean_squared_error(Y, Y_pred2)

print("Множинна лінійна регресія (normalized-losses + highway-mpg → price)")
print(f"  Вільний член   : {lm2.intercept_:.4f}")
print(f"  Коефіцієнти    : {dict(zip(X2.columns, lm2.coef_))}")
print(f"  R²             : {r2_mlr:.4f}")
print(f"  MSE            : {mse_mlr:.2f}")

plt.figure(figsize=(9, 5))
sns.kdeplot(Y,       label="Фактична ціна",    color="steelblue", fill=True, alpha=0.4)
sns.kdeplot(Y_pred2, label="Передбачена ціна", color="orange",    fill=True, alpha=0.4)
plt.title("Розподіл: фактична vs передбачена ціна (MLR)")
plt.xlabel("Ціна (price)")
plt.legend()
plt.tight_layout()
plt.show()

x_poly = df["engine-size"].values
y_poly = df["price"].values

sort_idx = np.argsort(x_poly)
x_sorted = x_poly[sort_idx]
y_sorted = y_poly[sort_idx]

degree = 11
poly_coeffs = np.polyfit(x_sorted, y_sorted, degree)
poly_fn     = np.poly1d(poly_coeffs)
y_pred_poly = poly_fn(x_sorted)

r2_poly  = r2_score(y_sorted, y_pred_poly)
mse_poly = mean_squared_error(y_sorted, y_pred_poly)

print(f"Поліноміальна регресія (ступінь={degree}, engine-size → price)")
print(f"  R²  : {r2_poly:.4f}")
print(f"  MSE : {mse_poly:.2f}")

x_line = np.linspace(x_sorted.min(), x_sorted.max(), 300)
plt.figure(figsize=(10, 5))
plt.scatter(x_sorted, y_sorted, color="steelblue", alpha=0.5, label="Фактичні дані")
plt.plot(x_line, poly_fn(x_line), color="tomato", linewidth=2,
         label=f"Поліноміальна підгонка (ступінь {degree})")
plt.title("Поліноміальна регресія (ступінь 11): engine-size vs price")
plt.xlabel("Об'єм двигуна (engine-size)")
plt.ylabel("Ціна (price)")
plt.legend()
plt.tight_layout()
plt.show()

# SLR: highway-mpg
lm_slr_hw = LinearRegression()
lm_slr_hw.fit(df[["highway-mpg"]], Y)
y_pred_slr_hw = lm_slr_hw.predict(df[["highway-mpg"]])
r2_slr_hw  = r2_score(Y, y_pred_slr_hw)
mse_slr_hw = mean_squared_error(Y, y_pred_slr_hw)

# MLR: 4 ознаки
X_mlr_ext = df[["horsepower", "curb-weight", "engine-size", "highway-mpg"]]
lm_mlr_ext = LinearRegression()
lm_mlr_ext.fit(X_mlr_ext, Y)
y_pred_mlr_ext = lm_mlr_ext.predict(X_mlr_ext)
r2_mlr_ext  = r2_score(Y, y_pred_mlr_ext)
mse_mlr_ext = mean_squared_error(Y, y_pred_mlr_ext)

# Поліноміальна (ступінь 11): highway-mpg
x_hw    = df["highway-mpg"].values
sort_hw = np.argsort(x_hw)
x_hw_s  = x_hw[sort_hw]
y_hw_s  = Y.values[sort_hw]
p11     = np.poly1d(np.polyfit(x_hw_s, y_hw_s, 11))
y_p11   = p11(x_hw_s)
r2_poly11  = r2_score(y_hw_s, y_p11)
mse_poly11 = mean_squared_error(y_hw_s, y_p11)

results = pd.DataFrame({
    "Модель": [
        "SLR (highway-mpg)",
        "MLR (4 ознаки)",
        "Поліноміальна ступ.11 (highway-mpg)"
    ],
    "R²":  [r2_slr_hw, r2_mlr_ext, r2_poly11],
    "MSE": [mse_slr_hw, mse_mlr_ext, mse_poly11]
})
print(results.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = ["steelblue", "orange", "tomato"]

axes[0].bar(results["Модель"], results["R²"], color=colors)
axes[0].set_title("Порівняння R²")
axes[0].set_ylabel("R²")
axes[0].set_ylim(0, 1)
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(results["Модель"], results["MSE"], color=colors)
axes[1].set_title("Порівняння MSE")
axes[1].set_ylabel("MSE")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.show()
