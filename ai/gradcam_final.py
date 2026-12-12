import tensorflow as tf
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from preprocessing_v3 import preprocess_image_v3

MODEL_PATH = Path("models/dr_model_300.keras")
OUTPUT_PATH = Path("outputs")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def generate_gradcam(model, image, class_index=None):

    base_model = model.get_layer("efficientnetb0")

    last_conv_layer = base_model.get_layer("top_conv")

    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    image_tensor = tf.convert_to_tensor(
        np.expand_dims(image, axis=0),
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        tape.watch(image_tensor)

        conv_outputs, features = feature_model(
            image_tensor,
            training=False
        )

        predictions = features

        base_index = model.layers.index(base_model)

        for layer in model.layers[base_index + 1:]:

            predictions = layer(
                predictions,
                training=False
            )

        if class_index is None:

            class_index = int(
                tf.argmax(predictions[0]).numpy()
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs[0] * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    return (
        heatmap.numpy(),
        predictions.numpy()[0]
    )


def create_overlay(image, heatmap):

    heatmap = cv2.resize(
        heatmap,
        (image.shape[1], image.shape[0])
    )

    heatmap_uint8 = np.uint8(
        np.clip(heatmap, 0, 1) * 255
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image.astype(np.uint8),
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return overlay


if __name__ == "__main__":

    print("\nLoading final model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    test_df = pd.read_csv(
        "dataset/test_split.csv"
    )

    # Test one image from each actual class
    for actual_class in range(5):

        sample = test_df[
            test_df["diagnosis"] == actual_class
        ].iloc[0]

        image_id = sample["id_code"]

        image_path = (
            Path("dataset/train_images")
            / f"{image_id}.png"
        )

        image = preprocess_image_v3(
            image_path
        )

        heatmap, probabilities = generate_gradcam(
            model,
            image
        )

        predicted_class = int(
            np.argmax(probabilities)
        )

        model_score = float(
            probabilities[predicted_class] * 100
        )

        overlay = create_overlay(
            image,
            heatmap
        )

        print("\n" + "=" * 50)

        print("Image ID:", image_id)

        print(
            "Actual Class:",
            CLASS_NAMES[actual_class]
        )

        print(
            "Predicted Class:",
            CLASS_NAMES[predicted_class]
        )

        print(
            f"Model Score: {model_score:.2f}%"
        )

        print(
            "Prediction:",
            "Correct"
            if actual_class == predicted_class
            else "Incorrect"
        )

        if np.max(heatmap) == 0:

            print(
                "Warning: No positive Grad-CAM activation."
            )

        # Display results
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(image)
        plt.title("Preprocessed Image")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(
            heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )
        plt.title("Grad-CAM Heatmap")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(overlay)
        plt.title("Grad-CAM Overlay")
        plt.axis("off")

        plt.suptitle(
            f"Actual: {CLASS_NAMES[actual_class]} | "
            f"Predicted: {CLASS_NAMES[predicted_class]} | "
            f"Score: {model_score:.2f}%"
        )

        plt.tight_layout()

        save_path = (
            OUTPUT_PATH
            / f"final_gradcam_class_{actual_class}.png"
        )

        plt.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", save_path)

    print("\nFinal Grad-CAM completed successfully!")
    print("All five Grad-CAM results saved!")