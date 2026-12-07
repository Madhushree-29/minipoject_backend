import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from data_loader import create_dataset
from augmentation import build_augmentation

EPOCHS = 10
LEARNING_RATE = 0.00001

tf.keras.utils.set_random_seed(42)

DATASET_PATH = Path("dataset")
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

# Load baseline model
model = tf.keras.models.load_model(
    MODEL_PATH / "dr_model_baseline.keras",
    compile=False
)

# Access EfficientNetB0
base_model = model.get_layer("efficientnetb0")

# Enable fine-tuning
base_model.trainable = True

# Freeze all pretrained layers
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze the last 30 layers
# Keep Batch Normalization layers frozen
for layer in base_model.layers[-30:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

# Compile with a low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Load datasets
train_dataset = create_dataset(
    DATASET_PATH / "train_split.csv",
    training=True
)

val_dataset = create_dataset(
    DATASET_PATH / "val_split.csv"
)

# Apply augmentation only to training data
augmentation = build_augmentation()


def augment_batch(images, labels):

    images = augmentation(
        images,
        training=True
    )

    images = tf.clip_by_value(
        images,
        0.0,
        255.0
    )

    return images, labels


train_dataset = train_dataset.map(
    augment_batch,
    num_parallel_calls=1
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

# Training callbacks
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(
        MODEL_PATH / "dr_model_improved.keras"
    ),
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.0000001,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    str(
        OUTPUT_PATH / "fine_tuning_history.csv"
    )
)

model.summary()

print("\nStarting model fine-tuning...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ]
)

print("\nFine-tuning completed!")
print("Improved candidate model saved successfully!")