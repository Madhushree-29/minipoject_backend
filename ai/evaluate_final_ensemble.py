import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader_v3 import create_dataset


# Configuration
MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")

TEST_CSV = Path("dataset/test_split.csv")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASSES = [0, 1, 2, 3, 4]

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
        "weight": 0.50
    },
    {
        "name": "Resolution 300",
        "file": "dr_model_300.keras",
        "weight": 0.25
    },
    {
        "name": "EfficientNetB3",
        "file": "dr_model_b3.keras",
        "weight": 0.25
    }
]


# Verify model files
for config in MODEL_CONFIGS:

    model_file = MODEL_PATH / config["file"]

    if not model_file.exists():
        raise FileNotFoundError(model_file)


# Load test dataset
print("\nPreparing test dataset...")

test_df = pd.read_csv(TEST_CSV)

y_true = test_df["diagnosis"].to_numpy(
    dtype=np.int32
)

image_ids = test_df["id_code"].astype(str).to_numpy()

test_dataset = create_dataset(
    TEST_CSV,
    training=False
)

print("Total test images:", len(test_df))
print("Test batches:", len(test_dataset))


# Load ensemble models
loaded_models = []

print("\nLoading final ensemble models...")

for config in MODEL_CONFIGS:

    model = tf.keras.models.load_model(

        MODEL_PATH / config["file"],

        compile=False
    )

    loaded_models.append(model)

    print(
        f"{config['name']} loaded successfully "
        f"— Weight: {config['weight'] * 100:.0f}%"
    )


# Generate ensemble predictions
print("\nGenerating final ensemble predictions...")

all_probabilities = []

actual_labels = []

total_batches = len(test_dataset)

for batch_number, (images, labels) in enumerate(
    test_dataset,
    start=1
):

    combined = np.zeros(
        (len(labels), 5),
        dtype=np.float64
    )

    for model, config in zip(
        loaded_models,
        MODEL_CONFIGS
    ):

        probabilities = model(
            images,
            training=False
        ).numpy()

        if probabilities.shape != (len(labels), 5):
            raise ValueError(
                "Invalid prediction shape!"
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                "Invalid probability values!"
            )

        if np.any(probabilities < 0):
            raise ValueError(
                "Negative probability values!"
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=0.0001
        ):
            raise ValueError(
                "Invalid probability sum!"
            )

        combined += (
            probabilities * config["weight"]
        )

    all_probabilities.append(combined)

    actual_labels.append(labels.numpy())

    print(
        f"Completed batch "
        f"{batch_number}/{total_batches}"
    )


# Combine all test predictions
ensemble_probabilities = np.concatenate(
    all_probabilities,
    axis=0
)

actual_labels = np.concatenate(
    actual_labels,
    axis=0
)

if not np.array_equal(
    actual_labels,
    y_true
):
    raise ValueError(
        "Test label order mismatch!"
    )

if ensemble_probabilities.shape != (
    len(y_true), 5
):
    raise ValueError(
        "Final probability shape mismatch!"
    )

if not np.allclose(
    ensemble_probabilities.sum(axis=1),
    1.0,
    atol=0.0001
):
    raise ValueError(
        "Ensemble probabilities are invalid!"
    )

print("\nAll predictions verified successfully!")


# Final predicted classes
y_pred = np.argmax(
    ensemble_probabilities,
    axis=1
)

model_scores = np.max(
    ensemble_probabilities,
    axis=1
)


# Calculate evaluation metrics
accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    labels=CLASSES,
    average="macro",
    zero_division=0
)

kappa = cohen_kappa_score(
    y_true,
    y_pred,
    labels=CLASSES,
    weights="quadratic"
)

class_recall = recall_score(
    y_true,
    y_pred,
    labels=CLASSES,
    average=None,
    zero_division=0
)

correct = int(
    np.sum(y_true == y_pred)
)

incorrect = len(y_true) - correct


# Check missed disease cases
missed_dr = int(
    np.sum(
        (y_true > 0) & (y_pred == 0)
    )
)

missed_referable_dr = int(
    np.sum(
        (y_true >= 2) & (y_pred < 2)
    )
)

dr_total = int(
    np.sum(y_true > 0)
)

referable_dr_total = int(
    np.sum(y_true >= 2)
)

dr_sensitivity = (
    (dr_total - missed_dr) / dr_total
    if dr_total > 0 else 0.0
)

referable_sensitivity = (
    (referable_dr_total - missed_referable_dr)
    / referable_dr_total
    if referable_dr_total > 0 else 0.0
)


# Classification report
report = classification_report(

    y_true,

    y_pred,

    labels=CLASSES,

    target_names=CLASS_NAMES,

    zero_division=0
)


# Confusion matrix
matrix = confusion_matrix(

    y_true,

    y_pred,

    labels=CLASSES
)


# Display final evaluation
print("\n" + "=" * 65)
print("FINAL ENSEMBLE TEST EVALUATION")
print("=" * 65)

print("Selected Model: Focal Ensemble B")
print("Image Resolution: 300 x 300")
print("Total Test Images:", len(y_true))

print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print(f"Macro Precision: {precision:.4f}")

print(f"Macro Recall: {recall:.4f}")

print(f"Macro F1-score: {f1:.4f}")

print(f"Quadratic Weighted Kappa: {kappa:.4f}")


# Individual disease-stage recall
print("\nDISEASE STAGE RECALL")
print("=" * 50)

for class_name, value in zip(
    CLASS_NAMES,
    class_recall
):

    print(
        f"{class_name}: {value * 100:.2f}%"
    )


# Display missed disease cases
print("\nMISSED DISEASE ANALYSIS")
print("=" * 50)

print(
    f"DR Predicted No DR: "
    f"{missed_dr}/{dr_total}"
)

print(
    f"Moderate or Worse DR Predicted "
    f"Below Moderate: "
    f"{missed_referable_dr}/{referable_dr_total}"
)

print(
    f"Any DR Sensitivity: "
    f"{dr_sensitivity * 100:.2f}%"
)

print(
    f"Moderate or Worse DR Sensitivity: "
    f"{referable_sensitivity * 100:.2f}%"
)

print("\nClassification Report:\n")
print(report)

print("\nConfusion Matrix:\n")
print(matrix)


# Save individual predictions
prediction_df = pd.DataFrame({

    "Image_ID": image_ids,

    "Actual_Class": y_true,

    "Predicted_Class": y_pred,

    "Actual_Stage": [
        CLASS_NAMES[i] for i in y_true
    ],

    "Predicted_Stage": [
        CLASS_NAMES[i] for i in y_pred
    ],

    "Model_Score_Percent":
        np.round(model_scores * 100, 2),

    "Correct": y_true == y_pred
})

for class_id in CLASSES:

    prediction_df[
        f"Class_{class_id}_Score"
    ] = ensemble_probabilities[:, class_id]

prediction_df.to_csv(

    OUTPUT_PATH / "final_ensemble_predictions.csv",

    index=False
)


# Save incorrect predictions
incorrect_df = prediction_df[
    prediction_df["Correct"] == False
]

incorrect_df.to_csv(

    OUTPUT_PATH
    / "final_ensemble_incorrect_predictions.csv",

    index=False
)


# Save test probabilities
np.savez_compressed(

    OUTPUT_PATH
    / "final_ensemble_test_probabilities.npz",

    labels=y_true,

    image_ids=image_ids.astype(str),

    probabilities=ensemble_probabilities
)


# Save final model configuration
final_config = {

    "model_name": "Focal Ensemble B",

    "image_size": 300,

    "preprocessing": "preprocessing_v3",

    "class_names": CLASS_NAMES,

    "models": MODEL_CONFIGS,

    "validation_accuracy_percent": 78.9617,

    "test_accuracy_percent":
        float(accuracy * 100),

    "test_macro_f1": float(f1),

    "test_kappa": float(kappa),

    "clinical_validation": False
}

with open(

    OUTPUT_PATH / "final_ensemble_config.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        final_config,
        file,
        indent=4
    )


# Save detailed evaluation report
with open(

    OUTPUT_PATH / "final_ensemble_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(
        "FINAL ENSEMBLE TEST EVALUATION\n\n"
    )

    file.write(
        "Selected Model: Focal Ensemble B\n"
    )

    file.write(
        f"Total Test Images: {len(y_true)}\n"
    )

    file.write(
        f"Correct Predictions: {correct}\n"
    )

    file.write(
        f"Incorrect Predictions: {incorrect}\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Macro Precision: {precision:.4f}\n"
    )

    file.write(
        f"Macro Recall: {recall:.4f}\n"
    )

    file.write(
        f"Macro F1: {f1:.4f}\n"
    )

    file.write(
        f"Kappa: {kappa:.4f}\n"
    )

    file.write("\nDisease Stage Recall:\n")

    for name, value in zip(
        CLASS_NAMES,
        class_recall
    ):

        file.write(
            f"{name}: {value * 100:.2f}%\n"
        )

    file.write(
        f"\nDR Predicted No DR: "
        f"{missed_dr}/{dr_total}\n"
    )

    file.write(
        f"Moderate or Worse DR Predicted "
        f"Below Moderate: "
        f"{missed_referable_dr}/"
        f"{referable_dr_total}\n"
    )

    file.write(
        f"Any DR Sensitivity: "
        f"{dr_sensitivity * 100:.2f}%\n"
    )

    file.write(
        f"Moderate or Worse DR Sensitivity: "
        f"{referable_sensitivity * 100:.2f}%\n"
    )

    file.write(
        "\nClassification Report:\n"
    )

    file.write(report)

    file.write(
        f"\nConfusion Matrix:\n{matrix}\n"
    )

    file.write(

        "\nLIMITATIONS:\n"

        "This is an academic research prototype.\n"

        "The model is not clinically validated.\n"

        "The test split was previously examined "
        "during earlier model evaluations.\n"

        "Model scores are not calibrated "
        "clinical confidence estimates.\n"

        "Predictions require qualified "
        "medical review.\n"
    )


# Generate confusion matrix graph
fig, ax = plt.subplots(
    figsize=(9, 7)
)

display = ConfusionMatrixDisplay(

    confusion_matrix=matrix,

    display_labels=CLASS_NAMES
)

display.plot(

    cmap="Blues",

    ax=ax,

    xticks_rotation=30
)

plt.title(
    "Final Ensemble Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "final_ensemble_confusion_matrix.png",

    dpi=150
)

plt.close()


# Generate disease-stage recall graph
plt.figure(figsize=(10, 6))

bars = plt.bar(

    CLASS_NAMES,

    class_recall * 100,

    color="royalblue"
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title(
    "Final Ensemble Disease Stage Recall"
)

plt.ylabel("Test Recall (%)")

plt.ylim(0, 110)

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "final_ensemble_class_recall.png",

    dpi=150
)

plt.close()


# Validation vs test accuracy graph
plt.figure(figsize=(7, 6))

bars = plt.bar(

    ["Validation", "Test"],

    [78.9617, accuracy * 100],

    color=["royalblue", "seagreen"]
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title(
    "Final Ensemble Validation vs Test Accuracy"
)

plt.ylabel("Accuracy (%)")

plt.ylim(0, 110)

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH
    / "final_ensemble_accuracy_comparison.png",

    dpi=150
)

plt.close()


print("\n" + "=" * 60)

print("Final ensemble evaluation completed!")

print("Final model configuration saved!")

print("Prediction results saved!")

print("All reports and graphs saved!")

print("Ready for final Grad-CAM implementation!")

print("=" * 60)