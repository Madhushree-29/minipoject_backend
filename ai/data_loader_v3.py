import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from preprocessing_v3 import preprocess_image_v3

IMAGE_SIZE = 300
BATCH_SIZE = 16

DATASET_PATH = Path("dataset")
IMAGE_FOLDER = DATASET_PATH / "train_images"


def load_image(image_path, label):

    image_path = image_path.numpy().decode("utf-8")

    image = preprocess_image_v3(image_path)

    image = image.astype(np.float32)

    return image, label


def process_image(image_path, label):

    image, label = tf.py_function(
        func=load_image,
        inp=[image_path, label],
        Tout=[tf.float32, tf.int32]
    )

    image.set_shape(
        (IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    label.set_shape(())

    return image, label


def create_dataset(csv_file, training=False):

    df = pd.read_csv(csv_file)

    image_paths = [
        str(IMAGE_FOLDER / f"{image_id}.png")
        for image_id in df["id_code"]
    ]

    labels = df["diagnosis"].values.astype(
        np.int32
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=42
        )

    dataset = dataset.map(
        process_image,
        num_parallel_calls=2
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(1)

    return dataset


# Test the higher-resolution data loader
if __name__ == "__main__":

    train_dataset = create_dataset(
        DATASET_PATH / "train_split.csv",
        training=True
    )

    val_dataset = create_dataset(
        DATASET_PATH / "val_split.csv",
        training=False
    )

    test_dataset = create_dataset(
        DATASET_PATH / "test_split.csv",
        training=False
    )

    print("\nHigher-resolution dataset created!")

    print("Training batches:", len(train_dataset))
    print("Validation batches:", len(val_dataset))
    print("Testing batches:", len(test_dataset))

    for images, labels in train_dataset.take(1):

        print("\nImage batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

        print("Image data type:", images.dtype)

        print(
            "Pixel range:",
            tf.reduce_min(images).numpy(),
            "to",
            tf.reduce_max(images).numpy()
        )

        print("Sample labels:", labels.numpy())

        assert images.shape[1:] == (300, 300, 3)

    print("\nHigher-resolution data loader successful!")