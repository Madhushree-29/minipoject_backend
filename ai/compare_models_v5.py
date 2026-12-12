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
OUTPUT_PATH = Path("outputs")

MODEL_PATH = Path(
    "models/dr_model_focal_resumed.keras"
)

VAL_CSV = Path("dataset/val_split.csv")

CLASSES = [0, 1, 2, 3, 4]

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


# Load validation labels
val_df = pd.read_csv(VAL_CSV)

y_true = val_df["diagnosis"].to_numpy()

image_ids = val_df["id_code"].astype(str).to_numpy()

print("\nValidation images:", len(y_true))


# Load previously saved probabilities
print("\nLoading previous model probabilities...")

with np.load(
    OUTPUT_PATH / "validation_probabilities.npz",
    allow_pickle=False
) as data:

    if not np.array_equal(
        data["labels"],
        y_true
    ):
        raise ValueError("Validation labels mismatch!")

    if not np.array_equal(
        data["image_ids"],
        image_ids
    ):
        raise ValueError("Validation image IDs mismatch!")

    probabilities = {

        "baseline": data["baseline"],

        "fine_tuned": data["fine_tuned"],

        "clahe": data["clahe"],

        "resolution_300": data["resolution_300"],

        "efficientnetb3": data["efficientnetb3"]
    }

print("Previous probabilities loaded successfully!")


# Load new Focal Loss model
print("\nLoading Focal Loss model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Focal Loss model loaded successfully!")


# Prepare validation dataset
val_dataset = create_dataset(
    VAL_CSV,
    training=False
)

print("\nGenerating Focal Loss predictions...")

focal_predictions = []

actual_labels = []

for images, labels in val_dataset:

    batch_predictions = model(
        images,
        training=False
    ).numpy()

    focal_predictions.append(
        batch_predictions
    )

    actual_labels.append(
        labels.numpy()
    )

focal_probabilities = np.concatenate(
    focal_predictions,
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
        "Focal Loss prediction order mismatch!"
    )

probabilities["focal"] = focal_probabilities


# Verify probability arrays
for name, values in probabilities.items():

    if values.shape != (len(y_true), 5):
        raise ValueError(
            f"Invalid probability shape: {name}"
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"Invalid probabilities: {name}"
        )

    if np.any(values < 0):
        raise ValueError(
            f"Negative probabilities: {name}"
        )

    if not np.allclose(
        values.sum(axis=1),
        1.0,
        atol=0.0001
    ):
        raise ValueError(
            f"Probability sum mismatch: {name}"
        )

print("\nAll probabilities verified!")


# Save updated probabilities
np.savez_compressed(

    OUTPUT_PATH / "final_validation_probabilities.npz",

    labels=y_true,

    image_ids=image_ids.astype(str),

    **probabilities
)


# Define new candidate configurations
configurations = {

    "Focal Loss": {
        "focal": 1.0
    },

    "Focal Ensemble A": {
        "baseline": 0.25,
        "resolution_300": 0.25,
        "efficientnetb3": 0.25,
        "focal": 0.25
    },

    "Focal Ensemble B": {
        "focal": 0.50,
        "resolution_300": 0.25,
        "efficientnetb3": 0.25
    },

    "Focal Ensemble C": {
        "focal": 0.50,
        "efficientnetb3": 0.50
    }
}


# Previous ensemble configurations
configurations["Weighted 9"] = {

    "baseline": 0.20,

    "fine_tuned": 0.10,

    "resolution_300": 0.20,

    "efficientnetb3": 0.50
}

configurations["Weighted 10"] = {

    "baseline": 0.20,

    "fine_tuned": 0.10,

    "resolution_300": 0.50,

    "efficientnetb3": 0.20
}

configurations["Ensemble C"] = {

    "baseline": 1 / 3,

    "resolution_300": 1 / 3,

    "efficientnetb3": 1 / 3
}


# Evaluate candidate function
def evaluate_candidate(name, combined_probabilities):

    y_pred = np.argmax(
        combined_probabilities,
        axis=1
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

    return {

        "Model": name,

        "Accuracy (%)": accuracy * 100,

        "Macro Precision": precision,

        "Macro Recall": recall,

        "Macro F1": f1,

        "Kappa": kappa,

        "Correct Predictions": correct,

        "Incorrect Predictions":
            len(y_true) - correct,

        "No DR Recall (%)":
            class_recall[0] * 100,

        "Mild Recall (%)":
            class_recall[1] * 100,

        "Moderate Recall (%)":
            class_recall[2] * 100,

        "Severe Recall (%)":
            class_recall[3] * 100,

        "PDR Recall (%)":
            class_recall[4] * 100,

        "DR Predicted No DR":
            missed_dr,

        "Referable DR Predicted Below Moderate":
            missed_referable_dr
    }


# Evaluate configurations
results = []

prediction_storage = {}

for name, weights in configurations.items():

    combined = np.zeros(
        (len(y_true), 5),
        dtype=np.float64
    )

    total_weight = sum(weights.values())

    for model_name, weight in weights.items():

        combined += (

            probabilities[model_name]

            * (weight / total_weight)
        )

    prediction_storage[name] = combined

    result = evaluate_candidate(
        name,
        combined
    )

    results.append(result)

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print(
        f"Accuracy: "
        f"{result['Accuracy (%)']:.2f}%"
    )

    print(
        f"Macro F1: "
        f"{result['Macro F1']:.4f}"
    )

    print(
        f"Macro Recall: "
        f"{result['Macro Recall']:.4f}"
    )

    print(
        f"Kappa: "
        f"{result['Kappa']:.4f}"
    )

    print(
        f"Severe Recall: "
        f"{result['Severe Recall (%)']:.2f}%"
    )

    print(
        f"PDR Recall: "
        f"{result['PDR Recall (%)']:.2f}%"
    )

    print(
        "DR Predicted No DR:",
        result["DR Predicted No DR"]
    )

    print(
        "Referable DR Predicted Below Moderate:",
        result["Referable DR Predicted Below Moderate"]
    )


# Create comparison table
comparison = pd.DataFrame(results)

comparison.to_csv(

    OUTPUT_PATH / "focal_model_comparison.csv",

    index=False
)


# Combine with previous experiments
previous_results = pd.read_csv(

    OUTPUT_PATH / "complete_model_comparison.csv"
)

previous_results = previous_results[

    ~previous_results["Model"].isin(
        comparison["Model"]
    )
]

all_results = pd.concat(

    [previous_results, comparison],

    ignore_index=True
)

all_results.to_csv(

    OUTPUT_PATH / "final_all_models_comparison.csv",

    index=False
)


# Rank all models
ranked_results = all_results.sort_values(

    by=[
        "Macro F1",
        "Kappa",
        "Accuracy (%)"
    ],

    ascending=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

display_columns = [

    "Model",

    "Accuracy (%)",

    "Macro F1",

    "Macro Recall",

    "Kappa",

    "Severe Recall (%)",

    "PDR Recall (%)"
]

print(

    ranked_results[display_columns]

    .round(4)

    .to_string(index=False)
)


# Save detailed classification reports
with open(

    OUTPUT_PATH / "focal_comparison_report.txt",

    "w",

    encoding="utf-8"

) as file:

    file.write(
        "FINAL VALIDATION MODEL COMPARISON\n\n"
    )

    file.write(
        ranked_results.round(4).to_string(
            index=False
        )
    )

    for name, combined in prediction_storage.items():

        y_pred = np.argmax(
            combined,
            axis=1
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

        file.write(
            f"\n\n{name}\n"
        )

        file.write(report)

        file.write(
            f"\nConfusion Matrix:\n{matrix}\n"
        )

    file.write(

        "\nValidation results are used for "
        "model selection. Repeated validation "
        "experiments may introduce selection bias. "
        "This is an academic prototype, "
        "not a clinically validated system.\n"
    )


# Save candidate configurations
with open(

    OUTPUT_PATH / "focal_candidate_configs.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        configurations,
        file,
        indent=4
    )


# Accuracy comparison graph
accuracy_results = all_results.sort_values(

    "Accuracy (%)",

    ascending=True
)

plt.figure(figsize=(12, 10))

bars = plt.barh(

    accuracy_results["Model"],

    accuracy_results["Accuracy (%)"],

    color="royalblue"
)

plt.bar_label(
    bars,
    fmt="%.2f%%"
)

plt.title("Final Model Accuracy Comparison")

plt.xlabel("Validation Accuracy (%)")

plt.xlim(0, 105)

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH / "final_model_accuracy_comparison.png",

    dpi=150
)

plt.close()


# Macro F1 comparison graph
f1_results = all_results.sort_values(

    "Macro F1",

    ascending=True
)

plt.figure(figsize=(12, 10))

bars = plt.barh(

    f1_results["Model"],

    f1_results["Macro F1"],

    color="seagreen"
)

plt.bar_label(
    bars,
    fmt="%.4f"
)

plt.title("Final Model Macro F1 Comparison")

plt.xlabel("Macro F1-score")

plt.xlim(0, 1.05)

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH / "final_model_f1_comparison.png",

    dpi=150
)

plt.close()


# Focal Loss confusion matrix
focal_labels = np.argmax(

    focal_probabilities,

    axis=1
)

focal_matrix = confusion_matrix(

    y_true,

    focal_labels,

    labels=CLASSES
)

fig, ax = plt.subplots(
    figsize=(9, 7)
)

display = ConfusionMatrixDisplay(

    confusion_matrix=focal_matrix,

    display_labels=CLASS_NAMES
)

display.plot(

    cmap="Blues",

    ax=ax,

    xticks_rotation=30
)

plt.title("Focal Loss Confusion Matrix")

plt.tight_layout()

plt.savefig(

    OUTPUT_PATH / "focal_confusion_matrix.png",

    dpi=150
)

plt.close()


# Display best overall metrics
print("\n" + "=" * 60)
print("BEST OVERALL RESULTS")
print("=" * 60)

for metric in [

    "Accuracy (%)",

    "Macro F1",

    "Macro Recall",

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

print("\nFocal Loss Confusion Matrix:")

print(focal_matrix)

print("\nFinal model comparison completed!")

print("All reports and graphs saved!")

print("Ready for final model selection!")