"""Спільні функції для практикуму 3 (Fashion-MNIST CNN)."""
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

BATCH_SIZE = 64
EPOCHS = 20
NUM_CLASSES = 10


def load_raw():
    return fashion_mnist.load_data()


def load_and_prepare():
    (train_X, train_Y), (test_X, test_Y) = load_raw()

    train_X = train_X.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    test_X = test_X.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    train_Y_oh = to_categorical(train_Y)
    test_Y_oh = to_categorical(test_Y)

    train_X, valid_X, train_label, valid_label = train_test_split(
        train_X, train_Y_oh, test_size=0.2, random_state=13
    )

    return {
        "train_X": train_X,
        "valid_X": valid_X,
        "train_label": train_label,
        "valid_label": valid_label,
        "test_X": test_X,
        "test_Y": test_Y,
        "test_Y_oh": test_Y_oh,
    }


def history_metric(history, name):
    """TF2: accuracy; старі версії: acc."""
    key = name
    if key not in history.history:
        key = name.replace("accuracy", "acc")
    return history.history[key]
