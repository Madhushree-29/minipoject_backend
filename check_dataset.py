import pandas as pd
from pathlib import Path

# Dataset paths
dataset = Path("dataset")
train_images = dataset / "train_images"
test_images = dataset / "test_images"

# Read CSV files
train_df = pd.read_csv(dataset / "train.csv")
test_df = pd.read_csv(dataset / "test.csv")

# Dataset information
print("Total training records:", len(train_df))
print("Total testing records:", len(test_df))

print("\nTraining images:", len(list(train_images.glob("*.png"))))
print("Testing images:", len(list(test_images.glob("*.png"))))

# Display first five records
print("\nFirst 5 records:")
print(train_df.head())

# Disease severity distribution
print("\nClass distribution:")
print(train_df["diagnosis"].value_counts().sort_index())

# Check missing values
print("\nMissing values:")
print(train_df.isnull().sum())

# Check missing training images
missing = []

for image_id in train_df["id_code"]:
    if not (train_images / f"{image_id}.png").exists():
        missing.append(image_id)

print("\nMissing training images:", len(missing))

print("\nDataset verification completed!")