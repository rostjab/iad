"""Практикум 1, частина 1: ручна кластеризація K-Means (clustering.csv)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

K = 3

# --- Завантаження ---
data_path = Path(__file__).parent / "clustering.csv"
if not data_path.exists():
    data_path = Path(__file__).parent.parent / "data" / "clustering.csv"

data = pd.read_csv(data_path)
print("=== head() ===")
print(data.head())
print(f"\nshape: {data.shape}")

X = data[["LoanAmount", "ApplicantIncome"]].copy()

# --- Початковий scatter ---
plt.figure(figsize=(8, 6))
plt.scatter(X["ApplicantIncome"], X["LoanAmount"], c="black")
plt.xlabel("AnnualIncome")
plt.ylabel("Loan Amount (In Thousands)")
plt.title("Вихідні дані")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part1_scatter_raw.png", dpi=120)
plt.show()

# --- K=3: випадкові центроїди ---
Centroids = X.sample(n=K, random_state=42)
print("\n=== Початкові центроїди ===")
print(Centroids)

plt.figure(figsize=(8, 6))
plt.scatter(X["ApplicantIncome"], X["LoanAmount"], c="black")
plt.scatter(Centroids["ApplicantIncome"], Centroids["LoanAmount"], c="red", s=120, marker="X")
plt.xlabel("AnnualIncome")
plt.ylabel("Loan Amount (In Thousands)")
plt.title(f"K={K}: випадкові центроїди")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part1_scatter_centroids.png", dpi=120)
plt.show()

# --- Ітерації K-Means (як у методичці) ---
diff = 1
j = 0
iteration = 0

while diff != 0:
    XD = X[["LoanAmount", "ApplicantIncome"]].copy()
    work = XD.copy()

    i = 1
    for _, row_c in Centroids.iterrows():
        distances = []
        for _, row_d in XD.iterrows():
            d1 = (row_c["ApplicantIncome"] - row_d["ApplicantIncome"]) ** 2
            d2 = (row_c["LoanAmount"] - row_d["LoanAmount"]) ** 2
            distances.append(np.sqrt(d1 + d2))
        work[i] = distances
        i += 1

    clusters = []
    for _, row in work.iterrows():
        min_dist = row[1]
        pos = 1
        for k in range(K):
            if row[k + 1] < min_dist:
                min_dist = row[k + 1]
                pos = k + 1
        clusters.append(pos)
    work["Cluster"] = clusters

    Centroids_new = work.groupby("Cluster").mean()[["LoanAmount", "ApplicantIncome"]]

    if j == 0:
        diff = 1
        j += 1
    else:
        diff = (
            (Centroids_new["LoanAmount"] - Centroids["LoanAmount"]).sum()
            + (Centroids_new["ApplicantIncome"] - Centroids["ApplicantIncome"]).sum()
        )
        print(f"Ітерація {iteration}: diff = {diff}")

    Centroids = Centroids_new.copy()
    X = work
    iteration += 1

    if iteration > 50:
        print("Зупинка: перевищено 50 ітерацій")
        break

print(f"\nЗбіжність за {iteration} ітерацій")
print("\n=== Розподіл по кластерах ===")
print(X["Cluster"].value_counts().sort_index())
print("\n=== Фінальні центроїди ===")
print(Centroids)

# --- Фінальна візуалізація ---
color = ["blue", "green", "cyan"]
plt.figure(figsize=(8, 6))
for k in range(K):
    cluster_data = X[X["Cluster"] == k + 1]
    plt.scatter(
        cluster_data["ApplicantIncome"],
        cluster_data["LoanAmount"],
        c=color[k],
        label=f"Cluster {k + 1}",
    )
plt.scatter(
    Centroids["ApplicantIncome"],
    Centroids["LoanAmount"],
    c="red",
    s=150,
    marker="X",
    label="Centroids",
)
plt.xlabel("Income")
plt.ylabel("Loan Amount (In Thousands)")
plt.title("K-Means: фінальні кластери")
plt.legend()
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part1_scatter_clusters.png", dpi=120)
plt.show()
