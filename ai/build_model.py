import tensorflow as tf
from keras.applications import EfficientNetB0
from keras import layers, models

IMAGE_SIZE = 224
NUM_CLASSES = 5


def build_model():

    # Load pretrained EfficientNetB0
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # Build classification model
    model = models.Sequential([
        base_model,

        layers.GlobalAveragePooling2D(),

        layers.Dropout(0.3),

        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    ])

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = build_model()

    model.summary()

    print("\nEfficientNetB0 model built successfully!")