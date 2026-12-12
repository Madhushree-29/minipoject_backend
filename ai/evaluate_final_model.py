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
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_loader_v3 import create_dataset

MODEL_PATH = Path("models")
OUTPUT_PATH = Path("outputs")
TEST_CSV = Path("dataset/test_split.csv")

OUTPUT_PATH.mkdir(exist_ok=True)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

CLASSES = [0, 1, 2, 3, 4]

# Load final selected model
print("\nLoading final selected model...")

model = tf.keras.models.load_model(
    MODEL_PATH / "dr_model_300.keras",
    compile=False
)

# Load held-out test dataset
test_dataset = create_dataset(
    TEST_CSV,
    training=False
)

y_true = []
y_pred = []
confidence_scores = []

print("\nEvaluating final model...\n")

# Generate predictions
for batch_number, (images, labels) in enumerate(
    test_dataset,
    start=1
):

    probabilities = model(
        images,
        training=False
    ).numpy()

    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)
    confidence_scores.extend(confidence)

    print(
        f"Completed batch "
        f"{batch_number}/{len(test_dataset)}"
    )

# Verify test labels
test_df = pd.read_csv(TEST_CSV)

if not np.array_equal(
    y_true,
    test_df["diagnosis"].values
):
    raise ValueError(
        "Test labels do not match!"
    )

# Calculate metrics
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

# Prepare final evaluation report
final_report = f"""
FINAL MODEL EVALUATION
========================================

Model: EfficientNetB0
Image Resolution: 300 x 300
Total Test Images: {len(y_true)}

Correct Predictions: {correct}
Incorrect Predictions: {incorrect}

Accuracy: {accuracy * 100:.2f}%
Macro Precision: {precision:.4f}
Macro Recall: {recall:.4f}
Macro F1-score: {f1:.4f}
Quadratic Weighted Kappa: {kappa:.4f}

Classification Report:

{report}

Confusion Matrix:

{matrix}

Limitations:
Academic screening prototype only.
Not clinically validated.
Test split was previously examined
during baseline evaluation.
"""

print(final_report)

# Save evaluation report
with open(
    OUTPUT_PATH / "final_evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(final_report)

# Save individual predictions
results = pd.DataFrame({
    "Image_ID": test_df["id_code"],
    "Actual_Class": y_true,
    "Predicted_Class": y_pred,
    "Model_Score_Percent":
        np.array(confidence_scores) * 100
})

results["Actual_Stage"] = [
    CLASS_NAMES[i] for i in y_true
]

results["Predicted_Stage"] = [
    CLASS_NAMES[i] for i in y_pred
]

results["Correct"] = (
    results["Actual_Class"]
    == results["Predicted_Class"]
)

results.to_csv(
    OUTPUT_PATH / "final_predictions.csv",
    index=False
)

# Save incorrect predictions separately
incorrect_results = results[
    results["Correct"] == False
]

incorrect_results.to_csv(
    OUTPUT_PATH / "incorrect_predictions.csv",
    index=False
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

plt.title("Final Model Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "final_confusion_matrix.png",
    dpi=150
)

plt.close()

print("\nFinal model evaluation completed!")
print("Evaluation report saved!")
print("Prediction results saved!")
print("Incorrect predictions saved!")
print("Confusion matrix saved!")