import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    cohen_kappa_score,
    precision_score,
    recall_score,
    f1_score
)

from data_loader import create_dataset

# Paths
DATASET_PATH = Path("dataset")
MODEL_PATH = Path("models/dr_model.keras")
OUTPUT_PATH = Path("outputs")

OUTPUT_PATH.mkdir(exist_ok=True)

# Disease class names
class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

# Load trained model
print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

# Load testing dataset
test_dataset = create_dataset(
    DATASET_PATH / "test_split.csv"
)

test_df = pd.read_csv(
    DATASET_PATH / "test_split.csv"
)

y_true = test_df["diagnosis"].values

# Predict disease severity
print("\nEvaluating model...\n")

predictions = model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

macro_f1 = f1_score(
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

# Display evaluation results
print("\nMODEL EVALUATION RESULTS")
print("-------------------------")

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Weighted Precision: {precision:.4f}")
print(f"Weighted Recall: {recall:.4f}")
print(f"Weighted F1-Score: {f1:.4f}")
print(f"Macro F1-Score: {macro_f1:.4f}")
print(f"Quadratic Weighted Kappa: {kappa:.4f}")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save evaluation report
with open(
    OUTPUT_PATH / "evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("MODEL EVALUATION RESULTS\n\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Weighted Precision: {precision:.4f}\n")
    file.write(f"Weighted Recall: {recall:.4f}\n")
    file.write(f"Weighted F1-Score: {f1:.4f}\n")
    file.write(f"Macro F1-Score: {macro_f1:.4f}\n")
    file.write(f"Quadratic Weighted Kappa: {kappa:.4f}\n\n")
    file.write(report)

# Generate confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation=45
)

plt.title("Diabetic Retinopathy Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nModel evaluation completed!")
print("Evaluation report and confusion matrix saved.")