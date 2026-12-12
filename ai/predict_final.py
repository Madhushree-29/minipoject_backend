import os
import sys
import json
import uuid
import argparse
import threading

import cv2
import numpy as np

from pathlib import Path
from functools import lru_cache


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_FOLDER = PROJECT_ROOT / "ai"

# Support direct execution and backend imports
if str(AI_FOLDER) not in sys.path:
    sys.path.insert(0, str(AI_FOLDER))


from preprocessing_v3 import preprocess_image_v3
from image_quality import check_image_quality

from gradcam_ensemble import (
    predict_ensemble,
    generate_ensemble_gradcam,
    create_overlay,
    CLASS_NAMES,
    MODEL_CONFIGS
)

from gradcam_masked import (
    create_retinal_mask,
    mask_heatmap,
    create_masked_overlay,
    calculate_background_activation
)

import tensorflow as tf


# Configuration
MODEL_FOLDER = PROJECT_ROOT / "models"

OUTPUT_FOLDER = (
    PROJECT_ROOT / "outputs" / "predictions"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_NAME = "Focal Ensemble B"

PREDICTION_LOCK = threading.Lock()


# Load models only once
@lru_cache(maxsize=1)
def load_final_models():

    models = []

    print("\nLoading final ensemble models...")

    for config in MODEL_CONFIGS:

        model_path = (
            MODEL_FOLDER / config["file"]
        )

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        models.append(model)

        print(
            f"{config['name']} loaded successfully!"
        )

    return models


# Basic image validation
def validate_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    supported_extensions = [
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp"
    ]

    if image_path.suffix.lower() not in supported_extensions:
        raise ValueError(
            "Unsupported image format."
        )

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise ValueError(
            "Unable to read the uploaded image."
        )

    height, width = image.shape[:2]

    if height < 100 or width < 100:
        raise ValueError(
            "Image resolution is too small."
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    if np.std(gray) < 2:
        raise ValueError(
            "Image appears blank or nearly uniform."
        )

    return {
        "width": int(width),
        "height": int(height),
        "basic_validation": "Passed"
    }


# Generate stage information
def get_stage_information(class_index):

    stage_information = {

        0: {
            "description":
                "The model predicts no visible "
                "diabetic retinopathy.",

            "recommendation":
                "Continue regular diabetic eye "
                "screening as advised by a doctor."
        },

        1: {
            "description":
                "The model predicts mild "
                "diabetic retinopathy.",

            "recommendation":
                "Consult an eye specialist for "
                "assessment and follow-up."
        },

        2: {
            "description":
                "The model predicts moderate "
                "diabetic retinopathy.",

            "recommendation":
                "Arrange an eye specialist "
                "assessment promptly."
        },

        3: {
            "description":
                "The model predicts severe "
                "diabetic retinopathy.",

            "recommendation":
                "Seek prompt ophthalmologist "
                "assessment."
        },

        4: {
            "description":
                "The model predicts proliferative "
                "diabetic retinopathy.",

            "recommendation":
                "Seek urgent ophthalmologist "
                "assessment."
        }
    }

    return stage_information[class_index]


# Save RGB image
def save_rgb_image(image, path):

    saved = cv2.imwrite(
        str(path),
        cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )
    )

    if not saved:
        raise IOError(
            f"Unable to save image: {path}"
        )


# Main reusable prediction function
def analyze_retinal_image(image_path):

    image_path = Path(image_path)

    # Step 1: Image quality gate
    quality = check_image_quality(image_path)

    if not quality["passed"]:
        review = quality["status"] == "Review Required"
        return {
            "status": "review_required" if review else "rejected",
            "image_name": image_path.name,
            "image_quality": quality,
            "prediction_performed": False,
            "predicted_class": None,
            "predicted_stage": None,
            "medical_review_required": True,
            "clinical_validation": False,
            "warnings": quality["issues"],
            "recommendation": (
                "Request qualified review or upload a clearer retinal image."
                if review else "Upload a valid retinal image."
            ),
            "disclaimer": (
                "No AI prediction was performed. Quality checks are experimental. "
                "This result does not rule out diabetic retinopathy."
            )
        }

    # Basic validation
    image_information = validate_image(
        image_path
    )

    # Step 2: Image preprocessing
    image = preprocess_image_v3(
        image_path
    )

    if image.shape != (300, 300, 3):
        raise ValueError(
            "Invalid preprocessed image shape."
        )

    # Step 3: Load and run ensemble
    with PREDICTION_LOCK:

        models = load_final_models()

        (
            predicted_class,
            probabilities,
            individual_predictions
        ) = predict_ensemble(
            models,
            image
        )

        if np.any(probabilities < 0):
            raise ValueError(
                "Invalid ensemble scores."
            )

        # Step 4: Generate Grad-CAM
        (
            original_heatmap,
            individual_heatmaps
        ) = generate_ensemble_gradcam(
            models,
            image,
            predicted_class
        )

    predicted_stage = CLASS_NAMES[
        predicted_class
    ]

    model_score = float(
        probabilities[predicted_class] * 100
    )

    # Step 5: Original Grad-CAM overlay
    original_overlay = create_overlay(
        image,
        original_heatmap
    )

    # Step 6: Retinal masking
    retinal_mask = create_retinal_mask(
        image
    )

    masked_heatmap = mask_heatmap(
        original_heatmap,
        retinal_mask
    )

    masked_overlay = create_masked_overlay(
        image,
        original_heatmap,
        retinal_mask
    )

    background_activation = (
        calculate_background_activation(
            original_heatmap,
            retinal_mask
        )
    )

    # Step 7: Create unique prediction folder
    prediction_id = uuid.uuid4().hex

    prediction_folder = (
        OUTPUT_FOLDER / prediction_id
    )

    prediction_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Step 8: Save generated images
    preprocessed_path = (
        prediction_folder / "preprocessed.png"
    )

    original_overlay_path = (
        prediction_folder / "original_overlay.png"
    )

    masked_overlay_path = (
        prediction_folder / "masked_overlay.png"
    )

    heatmap_path = (
        prediction_folder / "original_heatmap.png"
    )

    masked_heatmap_path = (
        prediction_folder / "masked_heatmap.png"
    )

    mask_path = (
        prediction_folder / "retinal_mask.png"
    )

    save_rgb_image(
        image,
        preprocessed_path
    )

    save_rgb_image(
        original_overlay,
        original_overlay_path
    )

    save_rgb_image(
        masked_overlay,
        masked_overlay_path
    )

    colored_heatmap = cv2.applyColorMap(
        np.uint8(
            np.clip(original_heatmap, 0, 1) * 255
        ),
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    save_rgb_image(
        colored_heatmap,
        heatmap_path
    )

    masked_color = cv2.applyColorMap(
        np.uint8(masked_heatmap * 255),
        cv2.COLORMAP_JET
    )

    masked_color = cv2.cvtColor(
        masked_color,
        cv2.COLOR_BGR2RGB
    )

    masked_color[retinal_mask == 0] = 0

    save_rgb_image(
        masked_color,
        masked_heatmap_path
    )

    saved = cv2.imwrite(
        str(mask_path),
        np.uint8(retinal_mask * 255)
    )

    if not saved:
        raise IOError(
            "Unable to save retinal mask."
        )

    # Step 9: All disease-class scores
    class_scores = {}

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        class_scores[class_name] = round(
            float(probabilities[index] * 100),
            2
        )

    # Step 10: Individual model results
    individual_results = []

    for config, scores in zip(
        MODEL_CONFIGS,
        individual_predictions
    ):

        class_id = int(
            np.argmax(scores)
        )

        individual_results.append({

            "model": config["name"],

            "weight": config["weight"],

            "predicted_stage":
                CLASS_NAMES[class_id],

            "model_score_percent":
                round(
                    float(scores[class_id] * 100),
                    2
                )
        })

    # Step 11: Stage information
    stage_information = get_stage_information(
        predicted_class
    )

    # Step 12: Review warnings
    warnings = []

    # Heuristic warning, not a validated threshold
    if model_score < 50:

        warnings.append(
            "Low maximum model score. "
            "The predicted stage is uncertain."
        )

    if background_activation > 20:

        warnings.append(
            "The original heatmap contains "
            "substantial activation outside "
            "the estimated retinal region."
        )

    if not np.any(masked_heatmap > 0):

        warnings.append(
            "No positive Grad-CAM activation "
            "remains inside the estimated "
            "retinal region."
        )

    warnings.append(
        "Basic image validation does not confirm "
        "that the image is a valid retinal photograph."
    )

    warnings.append(
        "All predictions require qualified "
        "medical review."
    )

    # Step 13: Structured result
    result = {

        "status": "success",

        "prediction_id": prediction_id,

        "model_name": MODEL_NAME,

        "image_name": image_path.name,

        "image_information": image_information,

        "image_quality": quality,
        "prediction_performed": True,

        "predicted_class": predicted_class,

        "predicted_stage": predicted_stage,

        "model_score_percent":
            round(model_score, 2),

        "class_scores_percent": class_scores,

        "individual_model_results":
            individual_results,

        "description":
            stage_information["description"],

        "recommendation":
            stage_information["recommendation"],

        "medical_review_required": True,

        "clinical_validation": False,

        "explainable_ai": {

            "method":
                "Weighted Ensemble Grad-CAM",

            "retinal_masking": True,

            "background_activation_percent":
                round(background_activation, 2),

            "retinal_coverage_percent":
                round(
                    float(np.mean(retinal_mask) * 100),
                    2
                ),

            "preprocessed_image":
                str(preprocessed_path),

            "original_heatmap":
                str(heatmap_path),

            "original_overlay":
                str(original_overlay_path),

            "masked_heatmap":
                str(masked_heatmap_path),

            "masked_overlay":
                str(masked_overlay_path),

            "retinal_mask":
                str(mask_path),

            "explanation":
                "Heatmaps visualize relative "
                "positive activation for the "
                "predicted class. Masking changes "
                "the visualization only and does "
                "not verify lesion locations."
        },

        "warnings": warnings,

        "disclaimer":
            "This is an academic AI screening "
            "prototype, not a medical diagnosis. "
            "Model scores are not calibrated "
            "clinical confidence estimates. "
            "Consult a qualified ophthalmologist."
    }

    # Step 14: Save JSON result
    json_path = (
        prediction_folder / "prediction_result.json"
    )

    result["result_file"] = str(json_path)

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    return result


# Terminal testing
def main():

    parser = argparse.ArgumentParser(
        description="Final DR Ensemble Prediction"
    )

    parser.add_argument(
        "image",
        help="Path to retinal image"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("AUTOMATIC RETINAL IMAGE PREDICTION")
    print("=" * 60)

    try:

        result = analyze_retinal_image(
            args.image
        )

        quality = result["image_quality"]
        print("\nImage Quality Status:", quality["status"])
        print("Quality Metrics:")
        for name, value in quality["metrics"].items():
            print(f"{name}: {value}")

        if result["status"] != "success":
            print("\nPrediction not performed.")
            for issue in quality["issues"]:
                print("-", issue)
            print("\nRecommendation:", result["recommendation"])
            print(result["disclaimer"])
            print("\nSTRUCTURED RESULT")
            print(json.dumps(result, indent=4, ensure_ascii=False))
            return

        print("\nPrediction completed successfully!")

        print("\nModel:", result["model_name"])

        print("Image:", result["image_name"])

        print(
            "Predicted Stage:",
            result["predicted_stage"]
        )

        print(
            f"Model Score: "
            f"{result['model_score_percent']:.2f}%"
        )

        print("\nDISEASE CLASS SCORES")

        for stage, score in (
            result["class_scores_percent"].items()
        ):

            print(f"{stage}: {score:.2f}%")

        print("\nINDIVIDUAL MODEL RESULTS")

        for model in result[
            "individual_model_results"
        ]:

            print(
                f"{model['model']}: "
                f"{model['predicted_stage']} "
                f"({model['model_score_percent']:.2f}%)"
            )

        print("\nDESCRIPTION")

        print(result["description"])

        print("\nRECOMMENDATION")

        print(result["recommendation"])

        print("\nWARNINGS")

        for warning in result["warnings"]:

            print("-", warning)

        print("\nGrad-CAM overlay saved:")

        print(
            result["explainable_ai"]["masked_overlay"]
        )

        print("\nJSON result saved:")

        print(result["result_file"])

        print("\n" + result["disclaimer"])

        print("\n" + "=" * 60)

        print("Automatic prediction completed!")

        print("=" * 60)

    except Exception as error:

        print("\nPrediction failed:")

        print(str(error))

        raise SystemExit(1)


if __name__ == "__main__":

    main()
