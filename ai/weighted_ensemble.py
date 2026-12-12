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

OUTPUT_PATH = Path("outputs")

PROBABILITY_FILE = (
    OUTPUT_PATH / "validation_probabilities.npz"
)

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

CLASSES = [0, 1, 2, 3, 4]

MODEL_NAMES = [
    "Baseline",
    "Fine-tuned",
    "CLAHE",
    "Resolution 300",
    "EfficientNetB3"
]

MODEL_FILES = [
    "dr_model_baseline.keras",
    "dr_model_improved.keras",
    "dr_model_clahe.keras",
    "dr_model_300.keras",
    "dr_model_b3.keras"
]

# Load saved validation probabilities
print("\nLoading saved validation probabilities...")

with np.load(
    PROBABILITY_FILE,
    allow_pickle=False
) as data:

    y_true = data["labels"]

    image_ids = data["image_ids"]

    probabilities = np.stack([
        data["baseline"],
        data["fine_tuned"],
        data["clahe"],
        data["resolution_300"],
        data["efficientnetb3"]
    ], axis=0)

# Verify validation dataset
val_df = pd.read_csv(
    "dataset/val_split.csv"
)

if not np.array_equal(
    y_true,
    val_df["diagnosis"].values
):
    raise ValueError(
        "Validation labels do not match!"
    )

if not np.array_equal(
    image_ids,
    val_df["id_code"].astype(str).to_numpy()
):
    raise ValueError(
        "Validation image IDs do not match!"
    )

if probabilities.shape != (
    5, len(y_true), 5
):
    raise ValueError(
        "Invalid probability shape!"
    )

if not np.all(np.isfinite(probabilities)):
    raise ValueError(
        "Invalid probability values!"
    )

if not np.allclose(
    probabilities.sum(axis=-1),
    1.0,
    atol=0.0001
):
    raise ValueError(
        "Probabilities do not sum to one!"
    )

print("Total validation images:", len(y_true))
print("Probability shape:", probabilities.shape)

# Define limited weight combinations
weight_configs = {

    "Weighted 1": [
        0.20, 0.20, 0.20, 0.20, 0.20
    ],

    "Weighted 2": [
        1/3, 0.00, 0.00, 1/3, 1/3
    ],

    "Weighted 3": [
        0.20, 0.10, 0.10, 0.30, 0.30
    ],

    "Weighted 4": [
        0.30, 0.00, 0.00, 0.40, 0.30
    ],

    "Weighted 5": [
        0.20, 0.00, 0.00, 0.40, 0.40
    ],

    "Weighted 6": [
        0.20, 0.20, 0.00, 0.30, 0.30
    ],

    "Weighted 7": [
        0.10, 0.10, 0.10, 0.35, 0.35
    ],

    "Weighted 8": [
        0.40, 0.00, 0.00, 0.30, 0.30
    ],

    "Weighted 9": [
        0.20, 0.10, 0.00, 0.20, 0.50
    ],

    "Weighted 10": [
        0.20, 0.10, 0.00, 0.50, 0.20
    ]
}

results = []
prediction_storage = {}

# Evaluate each weight combination
for name, weights in weight_configs.items():

    weights = np.array(
        weights,
        dtype=np.float64
    )

    weights = weights / weights.sum()

    # Calculate weighted probabilities
    combined_probabilities = np.average(
        probabilities,
        axis=0,
        weights=weights
    )

    y_pred = np.argmax(
        combined_probabilities,
        axis=1
    )

    prediction_storage[name] = (
        combined_probabilities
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

    correct = int(
        np.sum(y_true == y_pred)
    )

    incorrect = len(y_true) - correct

    results.append({

        "Model": name,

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

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Weights:", weights.round(4))

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
    )

    print(f"Macro F1: {f1:.4f}")
    print(f"Kappa: {kappa:.4f}")

    print(
        f"Severe Recall: "
        f"{class_recall[3] * 100:.2f}%"
    )

    print(
        f"PDR Recall: "
        f"{class_recall[4] * 100:.2f}%"
    )

# Create comparison table
comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT_PATH / "weighted_ensemble_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("WEIGHTED ENSEMBLE COMPARISON")
print("=" * 70)

print(
    comparison.round(4).to_string(
        index=False
    )
)

# Select best candidate using Macro F1
# Kappa and accuracy are tie-breakers
ranked_results = comparison.sort_values(
    by=[
        "Macro F1",
        "Kappa",
        "Accuracy (%)"
    ],
    ascending=False
)

best_result = ranked_results.iloc[0]

best_name = best_result["Model"]

best_weights = np.array(
    weight_configs[best_name],
    dtype=np.float64
)

best_weights = (
    best_weights / best_weights.sum()
)

best_probabilities = (
    prediction_storage[best_name]
)

best_predictions = np.argmax(
    best_probabilities,
    axis=1
)

print("\n" + "=" * 60)
print("BEST WEIGHTED ENSEMBLE")
print("=" * 60)

print("Selected Candidate:", best_name)

for model_name, weight in zip(
    MODEL_NAMES,
    best_weights
):

    print(
        f"{model_name}: "
        f"{weight * 100:.2f}%"
    )

print(
    f"\nAccuracy: "
    f"{best_result['Accuracy (%)']:.2f}%"
)

print(
    f"Macro F1: "
    f"{best_result['Macro F1']:.4f}"
)

print(
    f"Kappa: "
    f"{best_result['Kappa']:.4f}"
)

print(
    f"Severe Recall: "
    f"{best_result['Severe Recall (%)']:.2f}%"
)

print(
    f"PDR Recall: "
    f"{best_result['PDR Recall (%)']:.2f}%"
)

# Generate classification report
report = classification_report(
    y_true,
    best_predictions,
    labels=CLASSES,
    target_names=CLASS_NAMES,
    zero_division=0
)

matrix = confusion_matrix(
    y_true,
    best_predictions,
    labels=CLASSES
)

print("\nClassification Report:\n")
print(report)

print("\nConfusion Matrix:\n")
print(matrix)

# Save best candidate configuration
config = {

    "candidate": best_name,

    "selection_metric": "Macro F1",

    "models": [

        {
            "name": model_name,
            "file": model_file,
            "weight": float(weight)
        }

        for model_name, model_file, weight in zip(
            MODEL_NAMES,
            MODEL_FILES,
            best_weights
        )

        if weight > 0
    ],

    "validation_accuracy": float(
        best_result["Accuracy (%)"]
    ),

    "macro_f1": float(
        best_result["Macro F1"]
    ),

    "kappa": float(
        best_result["Kappa"]
    )
}

with open(
    OUTPUT_PATH / "best_ensemble_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )

# Save detailed report
with open(
    OUTPUT_PATH / "weighted_ensemble_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "BEST WEIGHTED ENSEMBLE CANDIDATE\n\n"
    )

    file.write(
        json.dumps(config, indent=4)
    )

    file.write(
        "\n\nClassification Report:\n"
    )

    file.write(report)

    file.write(
        f"\nConfusion Matrix:\n{matrix}\n"
    )

    file.write(
        "\nValidation results are used for "
        "model selection, not independent testing.\n"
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
    "Best Weighted Ensemble Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH
    / "weighted_ensemble_confusion_matrix.png",
    dpi=150
)

plt.close()

# Save accuracy comparison graph
plt.figure(figsize=(13, 6))

bars = plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"],
    color="royalblue"
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title(
    "Weighted Ensemble Accuracy Comparison"
)

plt.ylabel("Validation Accuracy (%)")
plt.ylim(0, 105)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH
    / "weighted_ensemble_accuracy.png",
    dpi=150
)

plt.close()

# Compare with previous models
previous_results = pd.read_csv(
    OUTPUT_PATH
    / "all_models_ensemble_comparison.csv"
)

all_results = pd.concat(
    [
        previous_results,
        comparison
    ],
    ignore_index=True
)

all_results.to_csv(
    OUTPUT_PATH
    / "complete_model_comparison.csv",
    index=False
)

print("\nBEST OVERALL RESULTS")

for metric in [
    "Accuracy (%)",
    "Macro F1",
    "Kappa",
    "Severe Recall (%)",
    "PDR Recall (%)"
]:

    best_value = all_results[metric].max()

    best_models = all_results.loc[
        np.isclose(
            all_results[metric],
            best_value
        ),
        "Model"
    ].tolist()

    print(
        f"{metric}: "
        f"{', '.join(best_models)} "
        f"({best_value:.4f})"
    )

print("\nWeighted ensemble evaluation completed!")
print("Best candidate configuration saved!")
print("All reports and graphs saved!")