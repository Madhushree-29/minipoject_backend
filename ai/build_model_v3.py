import tensorflow as tf

from keras.applications import EfficientNetB0
from keras import layers, models

IMAGE_SIZE = 300
NUM_CLASSES = 5


def build_model_v3():

    # Load pretrained EfficientNetB0
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # Build classification model
    model = models.Sequential(
        [
            layers.Input(
                shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
            ),

            base_model,

            layers.GlobalAveragePooling2D(),

            layers.Dropout(0.3),

            layers.Dense(
                NUM_CLASSES,
                activation="softmax"
            )
        ],
        name="DR_EfficientNetB0_300"
    )

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Test model architecture
if __name__ == "__main__":

    model = build_model_v3()

    model.summary()

    print("\nInput shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    # Test with a sample input
    sample_input = tf.zeros(
        (1, IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=tf.float32
    )

    predictions = model(
        sample_input,
        training=False
    )

    print("Prediction shape:", predictions.shape)

    print(
        "Probability sum:",
        tf.reduce_sum(predictions).numpy()
    )

    assert predictions.shape == (1, NUM_CLASSES)

    print("\nHigher-resolution model built successfully!")