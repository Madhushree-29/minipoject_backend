import cv2
from pathlib import Path

image_folder = Path("dataset/train_images")
image_files = list(image_folder.glob("*.png"))

corrupted = []
valid = 0

print("Checking training images...")

for i, image_path in enumerate(image_files, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        corrupted.append(image_path.name)
    else:
        valid += 1

    if i % 500 == 0:
        print(f"Checked {i}/{len(image_files)} images")

print("\nImage verification results:")
print("Total images:", len(image_files))
print("Valid images:", valid)
print("Corrupted images:", len(corrupted))

if corrupted:
    print("Corrupted image names:", corrupted)
else:
    print("All training images are readable!")