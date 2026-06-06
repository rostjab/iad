"""Практикум 3, частина 1: завантаження та аналіз Fashion-MNIST."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cnn_utils import CLASS_NAMES, load_raw

(train_X, train_Y), (test_X, test_Y) = load_raw()

print("Training data shape:", train_X.shape, train_Y.shape)
print("Testing data shape:", test_X.shape, test_Y.shape)

classes = np.unique(train_Y)
n_classes = len(classes)
print("Total number of outputs:", n_classes)
print("Output classes:", classes)

# Перші зображення train / test
plt.figure(figsize=[8, 4])
plt.subplot(121)
plt.imshow(train_X[0], cmap="gray")
plt.title(f"Train GT: {train_Y[0]} ({CLASS_NAMES[train_Y[0]]})")
plt.subplot(122)
plt.imshow(test_X[0], cmap="gray")
plt.title(f"Test GT: {test_Y[0]} ({CLASS_NAMES[test_Y[0]]})")
plt.tight_layout()
out = Path(__file__).parent / "part1_first_images.png"
plt.savefig(out, dpi=120)
print(f"Збережено: {out}")
plt.show()

# Кілька прикладів з різних класів
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    idx = np.where(train_Y == i)[0][0]
    ax.imshow(train_X[idx], cmap="gray")
    ax.set_title(f"{i}: {CLASS_NAMES[i]}")
    ax.axis("off")
plt.suptitle("Fashion-MNIST — 10 класів")
plt.tight_layout()
out2 = Path(__file__).parent / "part1_class_samples.png"
plt.savefig(out2, dpi=120)
print(f"Збережено: {out2}")
plt.show()

# Preprocessing preview
train_X_r = train_X.reshape(-1, 28, 28, 1).astype("float32") / 255.0
print("\nПісля reshape + /255:")
print("train_X shape:", train_X_r.shape, "dtype:", train_X_r.dtype)
print("min/max pixel:", train_X_r.min(), train_X_r.max())

from tensorflow.keras.utils import to_categorical

oh = to_categorical(train_Y)
print("Original label:", train_Y[0])
print("One-hot:", oh[0])

from sklearn.model_selection import train_test_split

tr_X, val_X, tr_y, val_y = train_test_split(
    train_X_r, oh, test_size=0.2, random_state=13
)
print("\nTrain/valid split:")
print(tr_X.shape, val_X.shape, tr_y.shape, val_y.shape)
