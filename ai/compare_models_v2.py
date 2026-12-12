import tensorflow as tf
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    confusion_matrix
)

from data_loader import create_dataset
from data_loader_v2 import create_dataset as create_clahe_dataset

MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")
VAL_CSV = Path("dataset/val_split.csv")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# Original validation dataset
val_dataset = create_dataset(
    VAL_CSV,
    training=False
)

# CLAHE validation dataset
clahe_val_dataset = create_clahe_dataset(
    VAL_CSV,
    training=False
)

# Models and their corresponding datasets
model_files = {
    "Baseline": {
        "filename": "dr_model_baseline.keras",
        "dataset": val_dataset
    },
    "Fine-tuned": {
        "filename": "dr_model_improved.keras",
        "dataset": val_dataset
    },
    "CLAHE": {
        "filename": "dr_model_clahe.keras",
        "dataset": clahe_val_dataset
    }
}

results = []
reports = []

expected_labels = pd.read_csv(
    VAL_CSV
)["diagnosis"].values

for model_name, config in model_files.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    model = tf.keras.models.load_model(
        MODEL_PATH / config["filename"],
        compile=False
    )

    evaluation_dataset = config["dataset"]

    y_true = []
    y_pred = []

    for images, labels in evaluation_dataset:

        predictions = model(
            images,
            training=False
        ).numpy()

        predicted_classes = np.argmax(
            predictions,
            axis=1
        )

        y_true.extend(labels.numpy())
        y_pred.extend(predicted_classes)

    # Verify validation samples and label order
    if not np.array_equal(y_true, expected_labels):
        raise ValueError(
            "Validation labels do not match the CSV."
        )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    kappa = cohen_kappa_score(
        y_true,
        y_pred,
        weights="quadratic"
    )

    class_recall = recall_score(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        average=None,
        zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4]
    )

    correct = int(
        np.sum(
            np.array(y_true) == np.array(y_pred)
        )
    )

    incorrect = len(y_true) - correct

    print(f"\nTotal Images: {len(y_true)}")
    print(f"Correct Predictions: {correct}")
    print(f"Incorrect Predictions: {incorrect}")

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")
    print(f"Quadratic Weighted Kappa: {kappa:.4f}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    results.append({
        "Model": model_name,
        "Accuracy (%)": accuracy * 100,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Kappa": kappa,
        "Correct Predictions": correct,
        "Incorrect Predictions": incorrect,
        "No DR Recall (%)": class_recall[0] * 100,
        "Mild Recall (%)": class_recall[1] * 100,
        "Moderate Recall (%)": class_recall[2] * 100,
        "Severe Recall (%)": class_recall[3] * 100,
        "PDR Recall (%)": class_recall[4] * 100
    })

    reports.append(
        f"{model_name}\n\n"
        f"Total Images: {len(y_true)}\n"
        f"Correct Predictions: {correct}\n"
        f"Incorrect Predictions: {incorrect}\n"
        f"Accuracy: {accuracy * 100:.2f}%\n"
        f"Quadratic Weighted Kappa: {kappa:.4f}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{matrix}\n"
    )

    del model
    tf.keras.backend.clear_session()

# Create final comparison table
comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("FINAL THREE-MODEL COMPARISON")
print("=" * 60)

print(
    comparison.round(4).to_string(index=False)
)

# Identify highest accuracy model
best_accuracy = comparison.loc[
    comparison["Accuracy (%)"].idxmax()
]

# Identify highest macro F1 model
best_f1 = comparison.loc[
    comparison["Macro F1"].idxmax()
]

# Identify highest Kappa model
best_kappa = comparison.loc[
    comparison["Kappa"].idxmax()
]

summary = (
    f"\nHighest Accuracy: "
    f"{best_accuracy['Model']} "
    f"({best_accuracy['Accuracy (%)']:.2f}%)\n"

    f"Highest Macro F1: "
    f"{best_f1['Model']} "
    f"({best_f1['Macro F1']:.4f})\n"

    f"Highest Kappa: "
    f"{best_kappa['Model']} "
    f"({best_kappa['Kappa']:.4f})\n"
)

print(summary)

# Save new comparison results
comparison.to_csv(
    OUTPUT_PATH / "model_comparison_v2.csv",
    index=False
)

with open(
    OUTPUT_PATH / "model_comparison_report_v2.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n\n".join(reports))

    file.write("\n\nFINAL COMPARISON\n")

    file.write(
        comparison.round(4).to_string(index=False)
    )

    file.write("\n")
    file.write(summary)

print("\nThree-model comparison completed successfully!")
print("Results saved in outputs folder.")