"""Практикум 3, частина 2: базова CNN без Dropout."""
from pathlib import Path

import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Flatten,
    LeakyReLU,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential

from cnn_utils import BATCH_SIZE, EPOCHS, NUM_CLASSES, history_metric, load_and_prepare

data = load_and_prepare()
train_X = data["train_X"]
valid_X = data["valid_X"]
train_label = data["train_label"]
valid_label = data["valid_label"]
test_X = data["test_X"]
test_Y_oh = data["test_Y_oh"]


def build_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation="linear", input_shape=(28, 28, 1), padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Conv2D(64, (3, 3), activation="linear", padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Conv2D(128, (3, 3), activation="linear", padding="same"),
        LeakyReLU(alpha=0.1),
        MaxPooling2D((2, 2), padding="same"),
        Flatten(),
        Dense(128, activation="linear"),
        LeakyReLU(alpha=0.1),
        Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(
        loss=keras.losses.CategoricalCrossentropy(),
        optimizer=keras.optimizers.Adam(),
        metrics=["accuracy"],
    )
    return model


model = build_model()
model.summary()

print(f"\nНавчання: epochs={EPOCHS}, batch_size={BATCH_SIZE}")
history = model.fit(
    train_X,
    train_label,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    verbose=1,
    validation_data=(valid_X, valid_label),
)

test_eval = model.evaluate(test_X, test_Y_oh, verbose=0)
print(f"Test loss: {test_eval[0]:.4f}")
print(f"Test accuracy: {test_eval[1]:.4f}")

# Графіки accuracy / loss
acc = history_metric(history, "accuracy")
val_acc = history_metric(history, "val_accuracy")
loss = history_metric(history, "loss")
val_loss = history_metric(history, "val_loss")
ep = range(len(acc))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(ep, acc, "bo-", label="Training accuracy")
plt.plot(ep, val_acc, "b^-", label="Validation accuracy")
plt.title("Model 1 — accuracy")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(ep, loss, "ro-", label="Training loss")
plt.plot(ep, val_loss, "r^-", label="Validation loss")
plt.title("Model 1 — loss")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
out = Path(__file__).parent / "part2_model1_curves.png"
plt.savefig(out, dpi=120)
print(f"Збережено: {out}")
plt.show()

model_path = Path(__file__).parent / "fashion_model_baseline.keras"
model.save(model_path)
print(f"Модель збережено: {model_path}")
