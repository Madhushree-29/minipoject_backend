import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# Dataset path
dataset_path = Path("dataset")

# Read labelled dataset
df = pd.read_csv(dataset_path / "train.csv")

# Split into 80% training and 20% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["diagnosis"]
)

# Split temporary data into validation and testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["diagnosis"]
)

# Save split datasets
train_df.to_csv(
    dataset_path / "train_split.csv",
    index=False
)

val_df.to_csv(
    dataset_path / "val_split.csv",
    index=False
)

test_df.to_csv(
    dataset_path / "test_split.csv",
    index=False
)

# Display results
print("Dataset splitting successful!")

print("\nTotal images:", len(df))
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

# Display class distribution
print("\nTraining class distribution:")
print(train_df["diagnosis"].value_counts().sort_index())

print("\nValidation class distribution:")
print(val_df["diagnosis"].value_counts().sort_index())

print("\nTesting class distribution:")
print(test_df["diagnosis"].value_counts().sort_index())

print("\nAll split CSV files saved successfully!")