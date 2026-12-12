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

from data_loader_v3 import create_dataset

MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")
VAL_CSV = Path("dataset/val_split.csv")

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

CLASSES = [0, 1, 2, 3, 4]

# Load previous four-model results
comparison = pd.read_csv(
    OUTPUT_PATH / "model_comparison_v3.csv"
)

# Load validation dataset
val_dataset = create_dataset(
    VAL_CSV,
    training=False
)

# Load EfficientNetB3
print("\nLoading EfficientNetB3 model...")

model = tf.keras.models.load_model(
    MODEL_PATH / "dr_model_b3.keras",
    compile=False
)

y_true = []
y_pred = []

print("\nEvaluating EfficientNetB3...\n")

# Generate predictions
for batch_number, (images, labels) in enumerate(
    val_dataset,
    start=1
):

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

    print(
        f"Completed batch "
        f"{batch_number}/{len(val_dataset)}"
    )

# Verify validation labels
expected_labels = pd.read_csv(
    VAL_CSV
)["diagnosis"].values

if not np.array_equal(
    y_true,
    expected_labels
):
    raise ValueError(
        "Validation labels do not match!"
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
    np.sum(
        np.array(y_true) == np.array(y_pred)
    )
)

incorrect = len(y_true) - correct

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

# Display EfficientNetB3 results
print("\n" + "=" * 60)
print("EFFICIENTNETB3 EVALUATION")
print("=" * 60)

print("Total Images:", len(y_true))
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1: {f1:.4f}")
print(f"Kappa: {kappa:.4f}")

print("\nClassification Report:\n")
print(report)

print("\nConfusion Matrix:\n")
print(matrix)

# Add EfficientNetB3 results
new_result = {
    "Model": "EfficientNetB3",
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
}

comparison = pd.concat(
    [
        comparison,
        pd.DataFrame([new_result])
    ],
    ignore_index=True
)

# Save five-model comparison
comparison.to_csv(
    OUTPUT_PATH / "model_comparison_v4.csv",
    index=False
)

# Save detailed report
previous_report = (
    OUTPUT_PATH / "model_comparison_report_v3.txt"
).read_text(encoding="utf-8")

with open(
    OUTPUT_PATH / "model_comparison_report_v4.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(previous_report)

    file.write("\n\nEFFICIENTNETB3\n\n")

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Macro F1: {f1:.4f}\n"
    )

    file.write(
        f"Kappa: {kappa:.4f}\n\n"
    )

    file.write(report)

    file.write(
        f"\nConfusion Matrix:\n{matrix}\n"
    )

# Display final comparison
print("\n" + "=" * 60)
print("FINAL FIVE-MODEL COMPARISON")
print("=" * 60)

print(
    comparison.round(4).to_string(
        index=False
    )
)

# Accuracy comparison graph
plt.figure(figsize=(11, 6))

bars = plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"],
    color=[
        "royalblue",
        "orange",
        "green",
        "purple",
        "teal"
    ]
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title("Five-Model Accuracy Comparison")
plt.ylabel("Validation Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "five_model_accuracy_comparison.png",
    dpi=150
)

plt.close()

# Disease-stage recall comparison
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

recall_data.plot(
    kind="bar",
    figsize=(13, 6)
)

plt.title("Disease Stage Recall Comparison")
plt.ylabel("Recall (%)")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "five_model_recall_comparison.png",
    dpi=150
)

plt.close()

# Identify best-performing models
print("\nBEST PERFORMING MODELS\n")

metrics = [
    "Accuracy (%)",
    "Macro F1",
    "Kappa",
    "Severe Recall (%)",
    "PDR Recall (%)"
]

for metric in metrics:

    best_value = comparison[metric].max()

    best_models = comparison.loc[
        np.isclose(
            comparison[metric],
            best_value
        ),
        "Model"
    ].tolist()

    print(
        f"{metric}: "
        f"{', '.join(best_models)} "
        f"({best_value:.4f})"
    )

print("\nFive-model comparison completed!")
print("All reports and graphs saved successfully!")