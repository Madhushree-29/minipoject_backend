import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing_v3 import preprocess_image_v3


# Configuration
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

MODEL_CONFIGS = [
    {
        "name": "Focal Loss",
        "file": "dr_model_focal_resumed.keras",
        "backbone": "efficientnetb0",
        "weight": 0.50
    },
    {
        "name": "Resolution 300",
        "file": "dr_model_300.keras",
        "backbone": "efficientnetb0",
        "weight": 0.25
    },
    {
        "name": "EfficientNetB3",
        "file": "dr_model_b3.keras",
        "backbone": "efficientnetb3",
        "weight": 0.25
    }
]


# Load ensemble models
def load_ensemble_models():

    loaded_models = []

    for config in MODEL_CONFIGS:

        model_file = MODEL_PATH / config["file"]

        if not model_file.exists():
            raise FileNotFoundError(model_file)

        model = tf.keras.models.load_model(
            model_file,
            compile=False
        )

        loaded_models.append(model)

        print(
            f"{config['name']} loaded successfully!"
        )

    return loaded_models


# Generate ensemble prediction
def predict_ensemble(models, image):

    image_tensor = tf.convert_to_tensor(
        np.expand_dims(image, axis=0),
        dtype=tf.float32
    )

    combined_probabilities = np.zeros(
        5,
        dtype=np.float64
    )

    individual_predictions = []

    for model, config in zip(
        models,
        MODEL_CONFIGS
    ):

        probabilities = model(
            image_tensor,
            training=False
        ).numpy()[0]

        if probabilities.shape != (5,):
            raise ValueError(
                "Invalid prediction shape."
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                "Invalid prediction scores."
            )

        if not np.allclose(
            probabilities.sum(),
            1.0,
            atol=0.0001
        ):
            raise ValueError(
                "Invalid probability sum."
            )

        combined_probabilities += (
            probabilities * config["weight"]
        )

        individual_predictions.append(
            probabilities
        )

    predicted_class = int(
        np.argmax(combined_probabilities)
    )

    return (
        predicted_class,
        combined_probabilities,
        individual_predictions
    )


# Generate Grad-CAM for one model
def generate_gradcam(
    model,
    image,
    backbone_name,
    class_index
):

    base_model = model.get_layer(
        backbone_name
    )

    last_conv_layer = base_model.get_layer(
        "top_conv"
    )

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

        base_index = model.layers.index(
            base_model
        )

        for layer in model.layers[
            base_index + 1:
        ]:

            predictions = layer(

                predictions,

                training=False
            )

        class_score = predictions[
            :, class_index
        ]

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

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = tf.math.divide_no_nan(

        heatmap,

        tf.reduce_max(heatmap)
    )

    heatmap = heatmap.numpy()

    if not np.all(np.isfinite(heatmap)):
        raise ValueError(
            "Invalid Grad-CAM heatmap."
        )

    heatmap = cv2.resize(

        heatmap,

        (image.shape[1], image.shape[0])
    )

    return heatmap


# Combine individual Grad-CAM heatmaps
def generate_ensemble_gradcam(
    models,
    image,
    predicted_class
):

    combined_heatmap = np.zeros(

        image.shape[:2],

        dtype=np.float32
    )

    individual_heatmaps = []

    for model, config in zip(
        models,
        MODEL_CONFIGS
    ):

        heatmap = generate_gradcam(

            model,

            image,

            config["backbone"],

            predicted_class
        )

        individual_heatmaps.append(
            heatmap
        )

        combined_heatmap += (

            heatmap * config["weight"]
        )

    max_value = np.max(
        combined_heatmap
    )

    if max_value > 0:

        combined_heatmap /= max_value

    return (
        combined_heatmap,
        individual_heatmaps
    )


# Create colored heatmap overlay
def create_overlay(image, heatmap):

    heatmap = np.clip(
        heatmap,
        0,
        1
    )

    heatmap_uint8 = np.uint8(
        heatmap * 255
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


# Main program
def main():

    print("\n" + "=" * 60)

    print("FINAL ENSEMBLE GRAD-CAM")

    print("=" * 60)

    print("\nLoading ensemble models...")

    models = load_ensemble_models()

    test_df = pd.read_csv(
        "dataset/test_split.csv"
    )

    results = []

    # Select one image from each actual class
    for actual_class in range(5):

        sample = test_df[
            test_df["diagnosis"] == actual_class
        ].iloc[0]

        image_id = str(
            sample["id_code"]
        )

        image_path = Path(
            "dataset/train_images"
        ) / f"{image_id}.png"

        image = preprocess_image_v3(
            image_path
        )

        print("\n" + "=" * 55)

        print("Image ID:", image_id)

        print(
            "Actual Stage:",
            CLASS_NAMES[actual_class]
        )

        # Ensemble prediction
        (
            predicted_class,
            probabilities,
            individual_predictions
        ) = predict_ensemble(

            models,

            image
        )

        model_score = float(

            probabilities[predicted_class] * 100
        )

        print(
            "Predicted Stage:",
            CLASS_NAMES[predicted_class]
        )

        print(
            f"Ensemble Model Score: "
            f"{model_score:.2f}%"
        )

        print(
            "Prediction Correct:",
            actual_class == predicted_class
        )

        # Individual model predictions
        print("\nIndividual Model Predictions:")

        for config, scores in zip(

            MODEL_CONFIGS,

            individual_predictions
        ):

            individual_class = int(
                np.argmax(scores)
            )

            individual_score = float(

                scores[individual_class] * 100
            )

            print(

                f"{config['name']}: "

                f"{CLASS_NAMES[individual_class]} "

                f"({individual_score:.2f}%)"
            )

        # Generate Grad-CAM
        print("\nGenerating Grad-CAM heatmaps...")

        (
            combined_heatmap,
            individual_heatmaps
        ) = generate_ensemble_gradcam(

            models,

            image,

            predicted_class
        )

        combined_overlay = create_overlay(

            image,

            combined_heatmap
        )

        # Create visualization
        fig, axes = plt.subplots(

            2,

            3,

            figsize=(15, 10)
        )

        axes[0, 0].imshow(image)

        axes[0, 0].set_title(
            "Preprocessed Retinal Image"
        )

        axes[0, 1].imshow(

            combined_heatmap,

            cmap="jet",

            vmin=0,

            vmax=1
        )

        axes[0, 1].set_title(
            "Combined Grad-CAM Heatmap"
        )

        axes[0, 2].imshow(
            combined_overlay
        )

        axes[0, 2].set_title(
            "Combined Grad-CAM Overlay"
        )

        # Display individual model overlays
        for index, config in enumerate(
            MODEL_CONFIGS
        ):

            individual_overlay = create_overlay(

                image,

                individual_heatmaps[index]
            )

            axes[1, index].imshow(
                individual_overlay
            )

            axes[1, index].set_title(

                f"{config['name']} "

                f"({config['weight'] * 100:.0f}% weight)"
            )

        for ax in axes.flat:

            ax.axis("off")

        fig.suptitle(

            f"Actual: {CLASS_NAMES[actual_class]} | "

            f"Predicted: {CLASS_NAMES[predicted_class]}\n"

            f"Ensemble Model Score: {model_score:.2f}%",

            fontsize=16,

            fontweight="bold"
        )

        fig.text(

            0.5,

            0.02,

            "All heatmaps explain the ensemble-predicted "
            "class. Combined heatmap is a weighted "
            "visualization, not verified lesion localization.",

            ha="center",

            fontsize=9
        )

        plt.tight_layout(
            rect=[0, 0.05, 1, 0.92]
        )

        save_path = (

            OUTPUT_PATH

            / f"ensemble_gradcam_class_{actual_class}.png"
        )

        plt.savefig(

            save_path,

            dpi=150,

            bbox_inches="tight"
        )

        plt.close(fig)

        print("Grad-CAM saved:", save_path)

        # Save combined overlay separately
        overlay_path = (

            OUTPUT_PATH

            / f"ensemble_overlay_class_{actual_class}.png"
        )

        saved = cv2.imwrite(

            str(overlay_path),

            cv2.cvtColor(

                combined_overlay,

                cv2.COLOR_RGB2BGR
            )
        )

        if not saved:
            raise IOError(
                f"Unable to save {overlay_path}"
            )

        results.append({

            "Image_ID": image_id,

            "Actual_Class": actual_class,

            "Actual_Stage":
                CLASS_NAMES[actual_class],

            "Predicted_Class": predicted_class,

            "Predicted_Stage":
                CLASS_NAMES[predicted_class],

            "Model_Score_Percent":
                round(model_score, 2),

            "Correct":
                actual_class == predicted_class,

            "Heatmap_File":
                str(save_path),

            "Overlay_File":
                str(overlay_path),

            "Combined_Heatmap_Nonzero":
                bool(np.max(combined_heatmap) > 0)
        })

    # Save Grad-CAM summary
    results_df = pd.DataFrame(results)

    results_df.to_csv(

        OUTPUT_PATH / "ensemble_gradcam_summary.csv",

        index=False
    )

    print("\n" + "=" * 60)

    print("FINAL GRAD-CAM SUMMARY")

    print("=" * 60)

    print(

        results_df[

            [
                "Actual_Stage",
                "Predicted_Stage",
                "Model_Score_Percent",
                "Correct",
                "Combined_Heatmap_Nonzero"
            ]

        ].to_string(index=False)
    )

    print("\nAll five Grad-CAM visualizations saved!")

    print("Individual model heatmaps generated!")

    print("Combined ensemble heatmaps generated!")

    print("Grad-CAM summary saved!")

    print("\nFinal ensemble Grad-CAM completed!")

    print("Ready for automatic image prediction!")


if __name__ == "__main__":

    main()