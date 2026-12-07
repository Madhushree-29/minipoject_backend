import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import preprocess_image

MODEL_PATH = Path("models/dr_model.keras")
OUTPUT_PATH = Path("outputs")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def generate_gradcam(model, image):

    # Prepare input image
    image_batch = np.expand_dims(
        image.astype(np.float32),
        axis=0
    )

    # Access EfficientNetB0
    base_model = model.get_layer("efficientnetb0")

    # Access the final convolutional layer
    last_conv_layer = base_model.get_layer("top_conv")

    # Create feature extraction model
    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    with tf.GradientTape() as tape:

        input_tensor = tf.convert_to_tensor(image_batch)

        tape.watch(input_tensor)

        conv_outputs, features = feature_model(
            input_tensor,
            training=False
        )

        # Pass features through classification layers
        predictions = features

        for layer in model.layers[1:]:
            predictions = layer(
                predictions,
                training=False
            )

        predicted_class = tf.argmax(
            predictions[0]
        )

        class_score = predictions[
            0, predicted_class
        ]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise RuntimeError(
            "Unable to calculate Grad-CAM gradients"
        )

    # Calculate channel weights
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    # Generate heatmap
    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    class_id = int(predicted_class.numpy())

    confidence = float(
        predictions[0, class_id].numpy()
    )

    return heatmap, class_id, confidence


def create_overlay(image, heatmap):

    heatmap = cv2.resize(
        heatmap,
        (image.shape[1], image.shape[0])
    )

    heatmap = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return colored_heatmap, overlay


if __name__ == "__main__":

    print("Loading trained model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Select a held-out test image
    test_df = pd.read_csv(
        "dataset/test_split.csv"
    )

    sample = test_df[test_df["diagnosis"] == 4].iloc[0]

    image_path = Path(
        "dataset/train_images"
    ) / f"{sample['id_code']}.png"

    actual_class = int(sample["diagnosis"])

    image = preprocess_image(image_path)

    heatmap, class_id, confidence = generate_gradcam(
        model,
        image
    )

    colored_heatmap, overlay = create_overlay(
        image,
        heatmap
    )

    print("\nGRAD-CAM RESULTS")
    print("----------------")

    print("Image:", image_path.name)

    print(
        "Actual class:",
        CLASS_NAMES[actual_class]
    )

    print(
        "Predicted class:",
        CLASS_NAMES[class_id]
    )

    print(
        f"Model confidence: {confidence * 100:.2f}%"
    )

    # Display results
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Preprocessed Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(colored_heatmap)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(
        f"Prediction: {CLASS_NAMES[class_id]}"
    )
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / f"gradcam_class_{actual_class}.png",
        dpi=300
    )

    plt.show()

    print("\nGrad-CAM generated successfully!")