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

from data_loader import create_dataset
from data_loader_v2 import (
    create_dataset as create_clahe_dataset
)
from data_loader_v3 import (
    create_dataset as create_300_dataset
)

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

# Load validation labels
val_df = pd.read_csv(VAL_CSV)

expected_labels = val_df[
    "diagnosis"
].values

# Create validation datasets
print("\nPreparing validation datasets...")

val_dataset = create_dataset(
    VAL_CSV,
    training=False
)

clahe_dataset = create_clahe_dataset(
    VAL_CSV,
    training=False
)

resolution_dataset = create_300_dataset(
    VAL_CSV,
    training=False
)

# Configure all five models
model_configs = {

    "Baseline": {
        "file": "dr_model_baseline.keras",
        "dataset": val_dataset
    },

    "Fine-tuned": {
        "file": "dr_model_improved.keras",
        "dataset": val_dataset
    },

    "CLAHE": {
        "file": "dr_model_clahe.keras",
        "dataset": clahe_dataset
    },

    "Resolution 300": {
        "file": "dr_model_300.keras",
        "dataset": resolution_dataset
    },

    "EfficientNetB3": {
        "file": "dr_model_b3.keras",
        "dataset": resolution_dataset
    }
}

# Store prediction probabilities
all_probabilities = {}

# Generate predictions for each model
for model_name, config in model_configs.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    model = tf.keras.models.load_model(
        MODEL_PATH / config["file"],
        compile=False
    )

    probabilities = []
    actual_labels = []

    dataset = config["dataset"]

    for batch_number, (images, labels) in enumerate(
        dataset,
        start=1
    ):

        predictions = model(
            images,
            training=False
        ).numpy()

        probabilities.append(predictions)

        actual_labels.extend(
            labels.numpy()
        )

        print(
            f"Completed batch "
            f"{batch_number}/{len(dataset)}"
        )

    # Combine batch predictions
    probabilities = np.concatenate(
        probabilities,
        axis=0
    )

    # Verify image order and labels
    if not np.array_equal(
        actual_labels,
        expected_labels
    ):

        raise ValueError(
            f"Label mismatch in {model_name}"
        )

    # Verify prediction shape
    if probabilities.shape != (
        len(expected_labels), 5
    ):

        raise ValueError(
            f"Invalid prediction shape: "
            f"{model_name}"
        )

    if not np.all(np.isfinite(probabilities)):

        raise ValueError(
            f"Invalid probabilities: {model_name}"
        )

    all_probabilities[
        model_name
    ] = probabilities

    individual_predictions = np.argmax(
        probabilities,
        axis=1
    )

    individual_accuracy = accuracy_score(
        expected_labels,
        individual_predictions
    )

    print(
        f"{model_name} Accuracy: "
        f"{individual_accuracy * 100:.2f}%"
    )

    # Release model memory
    del model

    tf.keras.backend.clear_session()


# Define ensemble configurations
ensemble_configs = {

    "Ensemble A": [
        "Baseline",
        "Fine-tuned",
        "CLAHE",
        "Resolution 300",
        "EfficientNetB3"
    ],

    "Ensemble B": [
        "Baseline",
        "CLAHE",
        "Resolution 300"
    ],

    "Ensemble C": [
        "Baseline",
        "Resolution 300",
        "EfficientNetB3"
    ]
}

results = []
reports = []

# Evaluate each ensemble
for ensemble_name, members in ensemble_configs.items():

    print("\n" + "=" * 60)
    print(ensemble_name)
    print("=" * 60)

    print("Models:", ", ".join(members))

    # Average prediction probabilities
    ensemble_probabilities = np.mean(
        [
            all_probabilities[name]
            for name in members
        ],
        axis=0
    )

    # Select highest probability class
    y_pred = np.argmax(
        ensemble_probabilities,
        axis=1
    )

    y_true = expected_labels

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

    # Display results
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

    # Store evaluation results
    results.append({

        "Model": ensemble_name,

        "Accuracy (%)": accuracy * 100,

        "Macro Precision": precision,

        "Macro Recall": recall,

        "Macro F1": f1,

        "Kappa": kappa,

        "Correct Predictions": correct,

        "Incorrect Predictions": incorrect,

        "No DR Recall (%)":
            class_recall[0] * 100,

        "Mild Recall (%)":
            class_recall[1] * 100,

        "Moderate Recall (%)":
            class_recall[2] * 100,

        "Severe Recall (%)":
            class_recall[3] * 100,

        "PDR Recall (%)":
            class_recall[4] * 100
    })

    reports.append(
        f"{ensemble_name}\n"
        f"Models: {', '.join(members)}\n"
        f"Accuracy: {accuracy * 100:.2f}%\n"
        f"Macro F1: {f1:.4f}\n"
        f"Kappa: {kappa:.4f}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{matrix}\n"
    )

    # Save confusion matrix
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
        f"{ensemble_name} Confusion Matrix"
    )

    plt.tight_layout()

    filename = ensemble_name.lower().replace(
        " ",
        "_"
    )

    plt.savefig(
        OUTPUT_PATH
        / f"{filename}_confusion_matrix.png",
        dpi=150
    )

    plt.close()


# Convert ensemble results into DataFrame
ensemble_results = pd.DataFrame(results)

# Save ensemble comparison
ensemble_results.to_csv(
    OUTPUT_PATH / "ensemble_comparison.csv",
    index=False
)

# Load previous five-model results
previous_results = pd.read_csv(
    OUTPUT_PATH / "model_comparison_v4.csv"
)

# Combine individual and ensemble results
comparison = pd.concat(
    [
        previous_results,
        ensemble_results
    ],
    ignore_index=True
)

comparison.to_csv(
    OUTPUT_PATH / "all_models_ensemble_comparison.csv",
    index=False
)

# Save detailed ensemble reports
with open(
    OUTPUT_PATH / "ensemble_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "\n\n".join(reports)
    )

# Save probabilities for future experiments
np.savez_compressed(
    OUTPUT_PATH / "validation_probabilities.npz",
    labels=expected_labels,
    image_ids=val_df["id_code"].astype(str).to_numpy(
        dtype=str
    ),
    baseline=all_probabilities["Baseline"],
    fine_tuned=all_probabilities["Fine-tuned"],
    clahe=all_probabilities["CLAHE"],
    resolution_300=all_probabilities["Resolution 300"],
    efficientnetb3=all_probabilities["EfficientNetB3"]
)

# Display final comparison
print("\n" + "=" * 70)
print("INDIVIDUAL AND ENSEMBLE MODEL COMPARISON")
print("=" * 70)

print(
    comparison.round(4).to_string(
        index=False
    )
)

# Generate accuracy comparison graph
plt.figure(figsize=(13, 6))

colors = [
    "royalblue"
] * len(previous_results) + [
    "seagreen"
] * len(ensemble_results)

bars = plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"],
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title(
    "Individual Models vs Ensemble Models"
)

plt.ylabel("Validation Accuracy (%)")
plt.ylim(0, 105)
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "ensemble_accuracy_comparison.png",
    dpi=150
)

plt.close()

# Generate disease-stage recall graph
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
    figsize=(15, 7)
)

plt.title(
    "Individual and Ensemble Disease Stage Recall"
)

plt.ylabel("Recall (%)")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "ensemble_recall_comparison.png",
    dpi=150
)

plt.close()

# Identify best models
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

print("\nEnsemble evaluation completed successfully!")
print("All comparison reports saved!")
print("All comparison graphs saved!")
print("Validation probabilities saved!")