import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

IMAGE_SIZE = 224


def preprocess_image(image_path):

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to read image")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Remove unnecessary black borders
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray > 10

    rows, cols = np.where(mask)

    if len(rows) > 0:
        image = image[
            rows.min():rows.max() + 1,
            cols.min():cols.max() + 1
        ]

    # Preserve aspect ratio while resizing
    h, w = image.shape[:2]

    scale = IMAGE_SIZE / max(h, w)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    image = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Calculate padding
    top = (IMAGE_SIZE - new_h) // 2
    bottom = IMAGE_SIZE - new_h - top

    left = (IMAGE_SIZE - new_w) // 2
    right = IMAGE_SIZE - new_w - left

    # Add padding to obtain a square image
    image = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0)
    )

    return image


# Test preprocessing on one retinal image
if __name__ == "__main__":

    dataset_path = Path("dataset/train_images")
    image_path = next(dataset_path.glob("*.png"))

    original = cv2.imread(str(image_path))
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    processed = preprocess_image(image_path)

    print("Original shape:", original.shape)
    print("Processed shape:", processed.shape)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(processed)
    plt.title("Preprocessed Image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Preprocessing successful!")