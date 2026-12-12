import tensorflow as tf


@tf.keras.utils.register_keras_serializable(
    package="DR"
)
class SparseFocalLoss(tf.keras.losses.Loss):

    def __init__(
        self,
        gamma=2.0,
        reduction="sum_over_batch_size",
        name="sparse_focal_loss",
        **kwargs
    ):

        super().__init__(
            reduction=reduction,
            name=name,
            **kwargs
        )

        self.gamma = gamma

    def call(self, y_true, y_pred):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        y_pred = tf.cast(
            y_pred,
            tf.float32
        )

        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon
        )

        y_true_one_hot = tf.one_hot(
            y_true,
            depth=tf.shape(y_pred)[-1],
            dtype=tf.float32
        )

        p_t = tf.reduce_sum(
            y_true_one_hot * y_pred,
            axis=-1
        )

        cross_entropy = -tf.math.log(p_t)

        focal_weight = tf.pow(
            1.0 - p_t,
            self.gamma
        )

        loss = focal_weight * cross_entropy

        return loss

    def get_config(self):

        config = super().get_config()

        config.update({
            "gamma": self.gamma
        })

        return config


if __name__ == "__main__":

    loss_function = SparseFocalLoss(
        gamma=2.0
    )

    actual_labels = tf.constant(
        [0, 1, 2, 3, 4]
    )

    predicted_probabilities = tf.constant([
        [0.90, 0.03, 0.03, 0.02, 0.02],
        [0.20, 0.40, 0.20, 0.10, 0.10],
        [0.10, 0.10, 0.60, 0.10, 0.10],
        [0.10, 0.20, 0.20, 0.30, 0.20],
        [0.10, 0.10, 0.30, 0.30, 0.20]
    ], dtype=tf.float32)

    loss_value = loss_function(
        actual_labels,
        predicted_probabilities
    )

    tf.debugging.assert_all_finite(
        loss_value,
        "Invalid focal loss value"
    )

    print("\nFocal Loss Test")
    print("========================")

    print("Gamma:", loss_function.gamma)

    print(
        "Loss Value:",
        float(loss_value.numpy())
    )

    print(
        "\nSparse Focal Loss "
        "implemented successfully!"
    )