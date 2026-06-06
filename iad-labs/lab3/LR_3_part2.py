"""Практикум 1, частина 2: sklearn K-Means + elbow curve (Wholesale customers)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# --- Завантаження ---
names = [
    "Wholesale customers data.csv",
    "Wholesale_customers_data.csv",
]
data_path = None
for name in names:
    for folder in [Path(__file__).parent, Path(__file__).parent.parent / "data"]:
        p = folder / name
        if p.exists():
            data_path = p
            break
    if data_path:
        break

if data_path is None:
    raise FileNotFoundError(
        "Не знайдено Wholesale customers data.csv у lab3/ або data/"
    )

data = pd.read_csv(data_path)
print("=== head() ===")
print(data.head())
print("\n=== describe() (до масштабування) ===")
print(data.describe())

# --- StandardScaler ---
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)
print("\n=== describe() (після StandardScaler) ===")
print(pd.DataFrame(data_scaled, columns=data.columns).describe().loc[["mean", "std"]])

# --- K=2, inertia ---
kmeans2 = KMeans(n_clusters=2, init="k-means++", random_state=42, n_init=10)
kmeans2.fit(data_scaled)
print(f"\nInertia (k=2): {kmeans2.inertia_:.4f}")

# --- Elbow curve k=1..19 ---
SSE = []
for cluster in range(1, 20):
    km = KMeans(n_clusters=cluster, init="k-means++", random_state=42, n_init=10)
    km.fit(data_scaled)
    SSE.append(km.inertia_)

frame = pd.DataFrame({"Cluster": range(1, 20), "SSE": SSE})
print("\n=== SSE (inertia) по k ===")
print(frame.to_string(index=False))

plt.figure(figsize=(12, 6))
plt.plot(frame["Cluster"], frame["SSE"], marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.title("Elbow curve")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part2_elbow.png", dpi=120)
plt.show()

# --- Фінальна модель: k=6 (в діапазоні 5–8 з методички) ---
N_CLUSTERS = 6
kmeans = KMeans(n_clusters=N_CLUSTERS, init="k-means++", random_state=42, n_init=10)
kmeans.fit(data_scaled)
pred = kmeans.predict(data_scaled)

print(f"\n=== Фінальна модель k={N_CLUSTERS} ===")
print(f"Inertia: {kmeans.inertia_:.4f}")
print("\nКількість точок у кожному кластері:")
print(pd.Series(pred).value_counts().sort_index())

result = pd.DataFrame(data_scaled, columns=data.columns)
result["cluster"] = pred
print("\nvalue_counts():")
print(result["cluster"].value_counts().sort_index())
