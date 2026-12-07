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

# Load validation dataset
val_dataset = create_dataset(
    Path("dataset/val_split.csv"),
    training=False
)

# Models to compare
model_files = {
    "Baseline": "dr_model_baseline.keras",
    "Fine-tuned": "dr_model_improved.keras"
}

results = []
reports = []

for model_name, filename in model_files.items():

    print("\n" + "=" * 50)
    print("Evaluating:", model_name)
    print("=" * 50)

    model = tf.keras.models.load_model(
        MODEL_PATH / filename,
        compile=False
    )

    y_true = []
    y_pred = []

    for images, labels in val_dataset:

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

    accuracy = accuracy_score(y_true, y_pred)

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
        "No DR Recall (%)": class_recall[0] * 100,
        "Mild Recall (%)": class_recall[1] * 100,
        "Moderate Recall (%)": class_recall[2] * 100,
        "Severe Recall (%)": class_recall[3] * 100,
        "PDR Recall (%)": class_recall[4] * 100
    })

    reports.append(
        f"{model_name}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{matrix}\n"
    )

# Create comparison table
comparison = pd.DataFrame(results)

print("\n" + "=" * 50)
print("FINAL MODEL COMPARISON")
print("=" * 50)

print(comparison.round(4).to_string(index=False))

# Save comparison results
comparison.to_csv(
    OUTPUT_PATH / "model_comparison.csv",
    index=False
)

with open(
    OUTPUT_PATH / "model_comparison_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n\n".join(reports))
    file.write("\n\nFINAL COMPARISON\n")
    file.write(
        comparison.round(4).to_string(index=False)
    )

print("\nModel comparison completed successfully!")
print("Results saved in outputs folder.")