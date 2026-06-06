"""Практикум 3, частина 3: CNN з Dropout, прогнози, classification report."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from tensorflow import keras
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    LeakyReLU,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential

from cnn_utils import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    NUM_CLASSES,
    history_metric,
    load_and_prepare,
)

data = load_and_prepare()
train_X = data["train_X"]
valid_X = data["valid_X"]
train_label = data["train_label"]
valid_label = data["valid_label"]
test_X = data["test_X"]
test_Y = data["test_Y"]
test_Y_oh = data["test_Y_oh"]


def build_dropout_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation="linear", input_shape=(28, 28, 1), padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation="linear", padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation="linear", padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Dropout(0.4),
        Flatten(),
        Dense(128, activation="linear"),
        LeakyReLU(alpha=0.1),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        loss=keras.losses.CategoricalCrossentropy(),
        optimizer=keras.optimizers.Adam(),
        metrics=["accuracy"],
    )
    return model


model = build_dropout_model()
model.summary()

print(f"\nНавчання (Dropout): epochs={EPOCHS}, batch_size={BATCH_SIZE}")
history = model.fit(
    train_X,
    train_label,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    verbose=1,
    validation_data=(valid_X, valid_label),
)

test_eval = model.evaluate(test_X, test_Y_oh, verbose=1)
print(f"Test loss: {test_eval[0]:.4f}")
print(f"Test accuracy: {test_eval[1]:.4f}")

acc = history_metric(history, "accuracy")
val_acc = history_metric(history, "val_accuracy")
loss = history_metric(history, "loss")
val_loss = history_metric(history, "val_loss")
ep = range(len(acc))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(ep, acc, "bo-", label="Training accuracy")
plt.plot(ep, val_acc, "b^-", label="Validation accuracy")
plt.title("Model 2 (Dropout) — accuracy")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(ep, loss, "ro-", label="Training loss")
plt.plot(ep, val_loss, "r^-", label="Validation loss")
plt.title("Model 2 (Dropout) — loss")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
out = Path(__file__).parent / "part3_model2_curves.png"
plt.savefig(out, dpi=120)
print(f"Збережено: {out}")
plt.show()

model_path = Path(__file__).parent / "fashion_model_dropout.keras"
model.save(model_path)
print(f"Модель збережено: {model_path}")

# Прогнози
predicted_probs = model.predict(test_X, verbose=0)
predicted_classes = np.argmax(np.round(predicted_probs), axis=1)
print("predicted shape:", predicted_classes.shape, "test_Y shape:", test_Y.shape)

correct_idx = np.where(predicted_classes == test_Y)[0]
incorrect_idx = np.where(predicted_classes != test_Y)[0]
print(f"Correct: {len(correct_idx)}, Incorrect: {len(incorrect_idx)}")

# Правильні прогнози
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    if i >= min(9, len(correct_idx)):
        ax.axis("off")
        continue
    idx = correct_idx[i]
    ax.imshow(test_X[idx].reshape(28, 28), cmap="gray")
    ax.set_title(
        f"Pred {predicted_classes[idx]}\nGT {test_Y[idx]}",
        fontsize=8,
    )
    ax.axis("off")
plt.suptitle("Правильні класифікації")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part3_correct.png", dpi=120)
plt.show()

# Неправильні прогнози
fig, axes = plt.subplots(3, 3, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    if i >= min(9, len(incorrect_idx)):
        ax.axis("off")
        continue
    idx = incorrect_idx[i]
    ax.imshow(test_X[idx].reshape(28, 28), cmap="gray")
    ax.set_title(
        f"Pred {predicted_classes[idx]} ({CLASS_NAMES[predicted_classes[idx]]})\n"
        f"GT {test_Y[idx]} ({CLASS_NAMES[test_Y[idx]]})",
        fontsize=7,
    )
    ax.axis("off")
plt.suptitle("Неправильні класифікації")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "part3_incorrect.png", dpi=120)
plt.show()

target_names = [f"Class {i} ({CLASS_NAMES[i]})" for i in range(NUM_CLASSES)]
print("\n=== Classification Report ===")
print(classification_report(test_Y, predicted_classes, target_names=target_names))
