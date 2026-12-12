import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from data_loader_v3 import create_dataset
from focal_loss import SparseFocalLoss


# Configuration
TOTAL_EPOCHS = 10

tf.keras.utils.set_random_seed(42)

DATASET_PATH = Path("dataset")
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

OLD_MODEL = MODEL_PATH / "dr_model_focal.keras"

NEW_MODEL = (
    MODEL_PATH / "dr_model_focal_resumed.keras"
)

OLD_HISTORY = (
    OUTPUT_PATH / "focal_training_history.csv"
)

NEW_HISTORY = (
    OUTPUT_PATH / "focal_resumed_history.csv"
)


# Verify existing files
if not OLD_MODEL.exists():
    raise FileNotFoundError(OLD_MODEL)

if not OLD_HISTORY.exists():
    raise FileNotFoundError(OLD_HISTORY)

if NEW_MODEL.exists() or NEW_HISTORY.exists():
    raise FileExistsError(
        "Resume files already exist. "
        "Check them before restarting."
    )


# Read previous training history
previous_history = pd.read_csv(OLD_HISTORY)

best_index = previous_history[
    "val_loss"
].idxmin()

best_row = previous_history.loc[best_index]

best_epoch = int(best_row["epoch"]) + 1

best_loss = float(best_row["val_loss"])

best_accuracy = float(
    best_row["val_accuracy"]
)

print("\nPREVIOUS TRAINING STATUS")
print("=" * 50)

print("Completed epochs:", len(previous_history))
print("Best saved epoch:", best_epoch)

print(
    f"Best validation accuracy: "
    f"{best_accuracy * 100:.2f}%"
)

print(
    f"Best validation loss: {best_loss:.4f}"
)


# Load saved model with optimizer state
print("\nLoading saved Focal Loss model...")

model = tf.keras.models.load_model(
    OLD_MODEL,
    custom_objects={
        "SparseFocalLoss": SparseFocalLoss
    },
    compile=True
)

print("Model loaded successfully!")

model.summary()


# Prepare datasets
print("\nPreparing datasets...")

train_dataset = create_dataset(
    DATASET_PATH / "train_split.csv",
    training=True
)

val_dataset = create_dataset(
    DATASET_PATH / "val_split.csv",
    training=False
)

print("Training batches:", len(train_dataset))
print("Validation batches:", len(val_dataset))


# Verify checkpoint performance
print("\nVerifying saved checkpoint...")

checkpoint_results = model.evaluate(
    val_dataset,
    verbose=1,
    return_dict=True
)

checkpoint_loss = float(
    checkpoint_results["loss"]
)

checkpoint_accuracy = float(
    checkpoint_results["accuracy"]
)

print(
    f"Checkpoint accuracy: "
    f"{checkpoint_accuracy * 100:.2f}%"
)

print(
    f"Checkpoint loss: "
    f"{checkpoint_loss:.4f}"
)

if not np.isclose(
    checkpoint_loss,
    best_loss,
    atol=0.001
):
    raise ValueError(
        "Checkpoint loss does not match "
        "previous training history."
    )

print("Checkpoint verification successful!")


# Calculate balanced class weights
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
    int(class_id): float(weight)
    for class_id, weight in zip(
        classes,
        weights
    )
}

print("\nBalanced Class Weights:")
print(class_weights)


# Preserve the original best checkpoint
model.save(NEW_MODEL)


# Save only if previous best loss improves
checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(NEW_MODEL),

    monitor="val_loss",

    mode="min",

    save_best_only=True,

    initial_value_threshold=best_loss,

    verbose=1
)


# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    mode="min",

    patience=3,

    baseline=best_loss,

    restore_best_weights=True,

    verbose=1
)


# Reduce learning rate
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    mode="min",

    factor=0.5,

    patience=2,

    min_lr=0.000001,

    verbose=1
)


# Save resumed history separately
csv_logger = tf.keras.callbacks.CSVLogger(

    str(NEW_HISTORY),

    append=False
)


# Resume training
print("\n" + "=" * 60)
print("RESUMING FOCAL LOSS TRAINING")
print("=" * 60)

print("Starting from Epoch:", best_epoch + 1)

print("Maximum Epochs:", TOTAL_EPOCHS)

print(
    "Learning Rate:",
    float(model.optimizer.learning_rate.numpy())
)

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    initial_epoch=best_epoch,

    epochs=TOTAL_EPOCHS,

    class_weight=class_weights,

    shuffle=False,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ]
)


# Combine original and resumed history
original_best_history = previous_history[
    previous_history["epoch"] < best_epoch
].copy()

resumed_history = pd.read_csv(NEW_HISTORY)

combined_history = pd.concat(

    [
        original_best_history,
        resumed_history
    ],

    ignore_index=True
)

combined_history.to_csv(

    OUTPUT_PATH
    / "focal_complete_training_history.csv",

    index=False
)


# Generate accuracy graph
epoch_numbers = combined_history["epoch"] + 1

plt.figure(figsize=(9, 6))

plt.plot(

    epoch_numbers,

    combined_history["accuracy"],

    marker="o",

    label="Training Accuracy"
)

plt.plot(

    epoch_numbers,

    combined_history["val_accuracy"],

    marker="o",

    label="Validation Accuracy"
)

plt.axvline(

    x=best_epoch,

    linestyle="--",

    color="gray",

    label="Resume Checkpoint"
)

plt.title("Focal Loss Complete Training Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "focal_resumed_accuracy_graph.png",

    dpi=150
)

plt.close()


# Generate loss graph
plt.figure(figsize=(9, 6))

plt.plot(

    epoch_numbers,

    combined_history["loss"],

    marker="o",

    label="Training Loss"
)

plt.plot(

    epoch_numbers,

    combined_history["val_loss"],

    marker="o",

    label="Validation Loss"
)

plt.axvline(

    x=best_epoch,

    linestyle="--",

    color="gray",

    label="Resume Checkpoint"
)

plt.title("Focal Loss Complete Training Loss")

plt.xlabel("Epoch")
plt.ylabel("Focal Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "focal_resumed_loss_graph.png",

    dpi=150
)

plt.close()


# Find overall best checkpoint
final_best_index = combined_history[
    "val_loss"
].idxmin()

final_best_row = combined_history.loc[
    final_best_index
]

final_best_epoch = int(
    final_best_row["epoch"]
) + 1

final_best_accuracy = float(
    final_best_row["val_accuracy"]
)

final_best_loss = float(
    final_best_row["val_loss"]
)


# Verify final saved model
print("\nVerifying final saved model...")

final_model = tf.keras.models.load_model(

    NEW_MODEL,

    custom_objects={
        "SparseFocalLoss": SparseFocalLoss
    },

    compile=True
)

final_results = final_model.evaluate(

    val_dataset,

    verbose=1,

    return_dict=True
)

if not np.isclose(
    final_results["loss"],
    final_best_loss,
    atol=0.001
):
    raise ValueError(
        "Final checkpoint verification failed."
    )


# Display final results
print("\n" + "=" * 60)
print("FOCAL LOSS RESUMED TRAINING RESULTS")
print("=" * 60)

print("Best Epoch:", final_best_epoch)

print(
    f"Best Validation Accuracy: "
    f"{final_best_accuracy * 100:.2f}%"
)

print(
    f"Best Validation Loss: "
    f"{final_best_loss:.4f}"
)

print(
    f"Verified Model Accuracy: "
    f"{final_results['accuracy'] * 100:.2f}%"
)

print("\nOriginal checkpoint preserved!")

print("Saved model:", NEW_MODEL)

print("Training history and graphs saved!")

print("\nFocal Loss resumed training completed!")