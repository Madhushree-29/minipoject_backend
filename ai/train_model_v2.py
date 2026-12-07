import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from build_model import build_model
from data_loader_v2 import create_dataset

EPOCHS = 10
LEARNING_RATE = 0.001

tf.keras.utils.set_random_seed(42)

DATASET_PATH = Path("dataset")
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

MODEL_PATH.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

# Load CLAHE-enhanced datasets
train_dataset = create_dataset(
    DATASET_PATH / "train_split.csv",
    training=True
)

val_dataset = create_dataset(
    DATASET_PATH / "val_split.csv",
    training=False
)

# Calculate class weights
train_df = pd.read_csv(
    DATASET_PATH / "train_split.csv"
)

classes = np.array([0, 1, 2, 3, 4])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["diagnosis"].values
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

print("\nClass weights:", class_weights)

# Build EfficientNetB0 model
model = build_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best CLAHE model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(
        MODEL_PATH / "dr_model_clahe.keras"
    ),
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

# Stop training if validation loss does not improve
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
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
    str(OUTPUT_PATH / "clahe_training_history.csv")
)

print("\nStarting CLAHE model training...\n")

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

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CLAHE Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "clahe_accuracy_graph.png",
    dpi=150
)

plt.close()

# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CLAHE Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "clahe_loss_graph.png",
    dpi=150
)

plt.close()

print("\nCLAHE model training completed!")
print("Best candidate model saved successfully!")
print("Accuracy and loss graphs saved!")