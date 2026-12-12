import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.utils.class_weight import (
    compute_class_weight
)

from build_model_v3 import build_model_v3
from data_loader_v3 import create_dataset
from focal_loss import SparseFocalLoss


# Training configuration
EPOCHS = 10
LEARNING_RATE = 0.001
GAMMA = 2.0

tf.keras.utils.set_random_seed(42)

DATASET_PATH = Path("dataset")
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)


# Load training and validation datasets
print("\nPreparing datasets...")

train_dataset = create_dataset(
    DATASET_PATH / "train_split.csv",
    training=True
)

val_dataset = create_dataset(
    DATASET_PATH / "val_split.csv",
    training=False
)

print(
    "Training batches:",
    len(train_dataset)
)

print(
    "Validation batches:",
    len(val_dataset)
)


# Calculate balanced class weights
train_df = pd.read_csv(
    DATASET_PATH / "train_split.csv"
)

classes = np.array([
    0, 1, 2, 3, 4
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["diagnosis"].values
)

class_weights = {

    int(class_id): float(weight)

    for class_id, weight in zip(
        classes,
        weights
    )
}

print("\nBalanced Class Weights:")

print(class_weights)


# Build EfficientNetB0 model
print("\nBuilding EfficientNetB0 model...")

model = build_model_v3()


# Compile using Focal Loss
model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss=SparseFocalLoss(
        gamma=GAMMA
    ),

    metrics=["accuracy"]
)

model.summary()


# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(
        MODEL_PATH / "dr_model_focal.keras"
    ),

    monitor="val_loss",

    save_best_only=True,

    mode="min",

    verbose=1
)


# Stop when validation loss stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=3,

    mode="min",

    restore_best_weights=True,

    verbose=1
)


# Reduce learning rate when required
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=0.000001,

    verbose=1
)


# Save training history
csv_logger = tf.keras.callbacks.CSVLogger(

    str(
        OUTPUT_PATH
        / "focal_training_history.csv"
    )
)


# Start training
print("\n" + "=" * 60)
print("FOCAL LOSS MODEL TRAINING")
print("=" * 60)

print("Architecture: EfficientNetB0")
print("Image Size: 300 x 300")
print("Loss Function: Sparse Focal Loss")
print("Gamma:", GAMMA)
print("Maximum Epochs:", EPOCHS)
print("Learning Rate:", LEARNING_RATE)

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    shuffle=False,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ]
)


# Extract training history
train_accuracy = history.history[
    "accuracy"
]

val_accuracy = history.history[
    "val_accuracy"
]

train_loss = history.history[
    "loss"
]

val_loss = history.history[
    "val_loss"
]

epoch_numbers = range(
    1,
    len(train_accuracy) + 1
)


# Generate accuracy graph
plt.figure(figsize=(9, 6))

plt.plot(
    epoch_numbers,
    train_accuracy,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epoch_numbers,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)

plt.title(
    "EfficientNetB0 Focal Loss Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "focal_accuracy_graph.png",

    dpi=150
)

plt.close()


# Generate loss graph
plt.figure(figsize=(9, 6))

plt.plot(
    epoch_numbers,
    train_loss,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epoch_numbers,
    val_loss,
    marker="o",
    label="Validation Loss"
)

plt.title(
    "EfficientNetB0 Focal Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Focal Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "focal_loss_graph.png",

    dpi=150
)

plt.close()


# Find best epoch
best_epoch_index = int(
    np.argmin(val_loss)
)

best_epoch = best_epoch_index + 1

best_accuracy = val_accuracy[
    best_epoch_index
]

best_loss = val_loss[
    best_epoch_index
]


# Display final training results
print("\n" + "=" * 60)
print("FOCAL LOSS TRAINING RESULTS")
print("=" * 60)

print("Best Epoch:", best_epoch)

print(
    f"Saved Model Validation Accuracy: "
    f"{best_accuracy * 100:.2f}%"
)

print(
    f"Best Validation Loss: "
    f"{best_loss:.4f}"
)

print("\nFocal Loss training completed!")

print(
    "Best candidate model saved successfully!"
)

print(
    "Accuracy and loss graphs saved!"
)