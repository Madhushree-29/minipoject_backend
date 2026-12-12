import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
from data_loader_v3 import create_dataset as create_300_dataset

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

CLASSES = [0, 1, 2, 3, 4]

# Load original validation dataset
val_dataset = create_dataset(
    VAL_CSV,
    training=False
)

# Load CLAHE validation dataset
clahe_val_dataset = create_clahe_dataset(
    VAL_CSV,
    training=False
)

# Load higher-resolution validation dataset
resolution_val_dataset = create_300_dataset(
    VAL_CSV,
    training=False
)

# Models and corresponding preprocessing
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
    },

    "Resolution 300": {
        "filename": "dr_model_300.keras",
        "dataset": resolution_val_dataset
    }
}

results = []
reports = []

expected_labels = pd.read_csv(
    VAL_CSV
)["diagnosis"].values

# Evaluate all four models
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

    # Verify validation labels
    if not np.array_equal(
        y_true,
        expected_labels
    ):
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

    report = classification_report(
        y_true,
        y_pred,
        labels=CLASSES,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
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
print("FINAL FOUR-MODEL COMPARISON")
print("=" * 60)

print(
    comparison.round(4).to_string(index=False)
)

# Identify best-performing models
best_accuracy = comparison.loc[
    comparison["Accuracy (%)"].idxmax()
]

best_f1 = comparison.loc[
    comparison["Macro F1"].idxmax()
]

best_kappa = comparison.loc[
    comparison["Kappa"].idxmax()
]

best_severe = comparison.loc[
    comparison["Severe Recall (%)"].idxmax()
]

best_pdr = comparison.loc[
    comparison["PDR Recall (%)"].idxmax()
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

    f"Highest Severe Recall: "
    f"{best_severe['Model']} "
    f"({best_severe['Severe Recall (%)']:.2f}%)\n"

    f"Highest PDR Recall: "
    f"{best_pdr['Model']} "
    f"({best_pdr['PDR Recall (%)']:.2f}%)\n"
)

print(summary)

# Save comparison CSV
comparison.to_csv(
    OUTPUT_PATH / "model_comparison_v3.csv",
    index=False
)

# Save comparison report
with open(
    OUTPUT_PATH / "model_comparison_report_v3.txt",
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

# Create accuracy comparison graph
plt.figure(figsize=(9, 6))

bars = plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"],
    color=[
        "steelblue",
        "orange",
        "seagreen",
        "purple"
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.title("DR Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Validation Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "four_model_accuracy_comparison.png",
    dpi=150
)

plt.close()

# Create disease-stage recall comparison graph
recall_columns = [
    "No DR Recall (%)",
    "Mild Recall (%)",
    "Moderate Recall (%)",
    "Severe Recall (%)",
    "PDR Recall (%)"
]

recall_data = comparison.set_index(
    "Model"
)[recall_columns].T

recall_data.index = CLASS_NAMES

ax = recall_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Disease Stage Recall Comparison")
ax.set_xlabel("Disease Stage")
ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 100)

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "four_model_recall_comparison.png",
    dpi=150
)

plt.close()

print("\nFour-model comparison completed successfully!")
print("Comparison report saved!")
print("Accuracy and recall graphs saved!")