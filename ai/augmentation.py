import tensorflow as tf


def build_augmentation():

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal"
            ),

            tf.keras.layers.RandomRotation(
                factor=0.05
            ),

            tf.keras.layers.RandomZoom(
                height_factor=0.05,
                width_factor=0.05
            ),

            tf.keras.layers.RandomContrast(
                factor=0.1
            )
        ],
        name="data_augmentation"
    )

    return augmentation


if __name__ == "__main__":

    augmentation = build_augmentation()

    augmentation.summary()

    print("\nData augmentation created successfully!")