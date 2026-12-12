import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from preprocessing_v3 import preprocess_image_v3

from gradcam_ensemble import (
    load_ensemble_models,
    predict_ensemble,
    generate_ensemble_gradcam,
    create_overlay,
    CLASS_NAMES
)


# Configuration
OUTPUT_PATH = Path("outputs")
OUTPUT_PATH.mkdir(exist_ok=True)

IMAGE_FOLDER = Path("dataset/train_images")
TEST_CSV = Path("dataset/test_split.csv")


# Create retinal region mask
def create_retinal_mask(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Separate retinal region from black background
    mask = np.uint8(gray > 10) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find retinal region
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError(
            "Retinal region could not be detected."
        )

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    retinal_mask = np.zeros_like(gray)

    cv2.drawContours(
        retinal_mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    retinal_mask = np.float32(
        retinal_mask > 0
    )

    return retinal_mask


# Apply retinal mask to heatmap
def mask_heatmap(heatmap, retinal_mask):

    if heatmap.shape != retinal_mask.shape:
        raise ValueError(
            "Heatmap and mask shapes do not match."
        )

    masked_heatmap = (
        heatmap * retinal_mask
    )

    # Preserve original heatmap intensity
    masked_heatmap = np.clip(
        masked_heatmap,
        0,
        1
    )

    return masked_heatmap


# Create masked overlay
def create_masked_overlay(
    image,
    heatmap,
    retinal_mask
):

    masked_heatmap = mask_heatmap(
        heatmap,
        retinal_mask
    )

    heatmap_uint8 = np.uint8(
        masked_heatmap * 255
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Stronger activation receives more color
    alpha = (
        0.45 * masked_heatmap
    )[:, :, np.newaxis]

    overlay = (
        image.astype(np.float32) * (1 - alpha)
        + colored_heatmap.astype(np.float32) * alpha
    )

    overlay = np.uint8(
        np.clip(overlay, 0, 255)
    )

    # Preserve original background pixels
    overlay[retinal_mask == 0] = (
        image[retinal_mask == 0]
    )

    return overlay


# Measure background activation
def calculate_background_activation(
    heatmap,
    retinal_mask
):

    total_activation = float(
        np.sum(heatmap)
    )

    background_activation = float(
        np.sum(
            heatmap * (1 - retinal_mask)
        )
    )

    if total_activation <= 0:
        return 0.0

    return (
        background_activation
        / total_activation
    ) * 100


# Main program
def main():

    print("\n" + "=" * 60)
    print("MASKED ENSEMBLE GRAD-CAM")
    print("=" * 60)

    print("\nLoading final ensemble models...")

    models = load_ensemble_models()

    test_df = pd.read_csv(TEST_CSV)

    results = []

    # Test one image from each disease class
    for actual_class in range(5):

        sample = test_df[
            test_df["diagnosis"] == actual_class
        ].iloc[0]

        image_id = str(
            sample["id_code"]
        )

        image_path = (
            IMAGE_FOLDER / f"{image_id}.png"
        )

        image = preprocess_image_v3(
            image_path
        )

        print("\n" + "=" * 55)

        print("Image ID:", image_id)

        print(
            "Actual Stage:",
            CLASS_NAMES[actual_class]
        )

        # Original ensemble prediction
        (
            predicted_class,
            probabilities,
            _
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
            f"Model Score: {model_score:.2f}%"
        )

        # Generate original Grad-CAM
        (
            original_heatmap,
            _
        ) = generate_ensemble_gradcam(
            models,
            image,
            predicted_class
        )

        original_overlay = create_overlay(
            image,
            original_heatmap
        )

        # Create retinal mask
        retinal_mask = create_retinal_mask(
            image
        )

        retinal_coverage = float(
            np.mean(retinal_mask) * 100
        )

        # Generate masked Grad-CAM
        masked_heatmap = mask_heatmap(
            original_heatmap,
            retinal_mask
        )

        masked_overlay = create_masked_overlay(
            image,
            original_heatmap,
            retinal_mask
        )

        # Measure background activation
        before = calculate_background_activation(
            original_heatmap,
            retinal_mask
        )

        after = calculate_background_activation(
            masked_heatmap,
            retinal_mask
        )

        print(
            f"Retinal Mask Coverage: "
            f"{retinal_coverage:.2f}%"
        )

        print(
            f"Background Activation Before Masking: "
            f"{before:.2f}%"
        )

        print(
            f"Background Activation After Masking: "
            f"{after:.2f}%"
        )

        # Verify background masking
        if not np.allclose(
            masked_heatmap[retinal_mask == 0],
            0
        ):
            raise ValueError(
                "Background masking failed."
            )

        # Verify original background is preserved
        if not np.array_equal(
            masked_overlay[retinal_mask == 0],
            image[retinal_mask == 0]
        ):
            raise ValueError(
                "Background preservation failed."
            )

        # Create comparison visualization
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
            original_heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )

        axes[0, 1].set_title(
            "Original Grad-CAM"
        )

        axes[0, 2].imshow(
            original_overlay
        )

        axes[0, 2].set_title(
            "Original Overlay"
        )

        axes[1, 0].imshow(
            retinal_mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1, 0].set_title(
            "Retinal Region Mask"
        )

        axes[1, 1].imshow(
            masked_heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )

        axes[1, 1].set_title(
            "Masked Grad-CAM"
        )

        axes[1, 2].imshow(
            masked_overlay
        )

        axes[1, 2].set_title(
            "Masked Overlay"
        )

        for ax in axes.flat:
            ax.axis("off")

        fig.suptitle(
            f"Actual: {CLASS_NAMES[actual_class]} | "
            f"Predicted: {CLASS_NAMES[predicted_class]}\n"
            f"Model Score: {model_score:.2f}%",
            fontsize=16,
            fontweight="bold"
        )

        fig.text(
            0.5,
            0.02,
            "Masking improves visualization only. "
            "Predictions and underlying model attention "
            "remain unchanged.",
            ha="center",
            fontsize=10
        )

        plt.tight_layout(
            rect=[0, 0.05, 1, 0.92]
        )

        comparison_path = (
            OUTPUT_PATH
            / f"masked_gradcam_class_{actual_class}.png"
        )

        plt.savefig(
            comparison_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        # Save masked overlay separately
        overlay_path = (
            OUTPUT_PATH
            / f"masked_overlay_class_{actual_class}.png"
        )

        saved = cv2.imwrite(
            str(overlay_path),
            cv2.cvtColor(
                masked_overlay,
                cv2.COLOR_RGB2BGR
            )
        )

        if not saved:
            raise IOError(
                f"Unable to save {overlay_path}"
            )

        # Save retinal mask separately
        mask_path = (
            OUTPUT_PATH
            / f"retinal_mask_class_{actual_class}.png"
        )

        saved = cv2.imwrite(
            str(mask_path),
            np.uint8(retinal_mask * 255)
        )

        if not saved:
            raise IOError(
                f"Unable to save {mask_path}"
            )

        print(
            "Comparison saved:",
            comparison_path
        )

        print(
            "Masked overlay saved:",
            overlay_path
        )

        print("Background masking verified!")

        results.append({

            "Image_ID": image_id,

            "Actual_Stage":
                CLASS_NAMES[actual_class],

            "Predicted_Stage":
                CLASS_NAMES[predicted_class],

            "Model_Score_Percent":
                round(model_score, 2),

            "Correct":
                actual_class == predicted_class,

            "Retinal_Coverage_Percent":
                round(retinal_coverage, 2),

            "Background_Activation_Before":
                round(before, 2),

            "Background_Activation_After":
                round(after, 2),

            "Masked_Heatmap_Nonzero":
                bool(np.max(masked_heatmap) > 0)

        })

    # Save summary
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH / "masked_gradcam_summary.csv",
        index=False
    )

    print("\n" + "=" * 60)

    print("MASKED GRAD-CAM SUMMARY")

    print("=" * 60)

    print(
        results_df[
            [
                "Actual_Stage",
                "Predicted_Stage",
                "Background_Activation_Before",
                "Background_Activation_After",
                "Masked_Heatmap_Nonzero"
            ]
        ].to_string(index=False)
    )

    print("\nAll five masked heatmaps saved!")

    print("All five retinal masks saved!")

    print("Original Grad-CAM files preserved!")

    print("Model predictions remain unchanged!")

    print("Masked Grad-CAM completed successfully!")

    print("Ready for automatic image prediction!")


if __name__ == "__main__":
    main()