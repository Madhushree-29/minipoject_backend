import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from preprocessing import preprocess_image


def preprocess_image_v2(image_path):

    # Use existing preprocessing
    image = preprocess_image(image_path)

    # Convert RGB to LAB colour space
    lab = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2LAB
    )

    # Separate colour channels
    l, a, b = cv2.split(lab)

    # Create CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    # Enhance brightness channel
    enhanced_l = clahe.apply(l)

    # Merge channels
    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    # Convert back to RGB
    enhanced_image = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    # Preserve black background
    mask = np.any(image > 0, axis=2)

    enhanced_image[~mask] = 0

    return enhanced_image


if __name__ == "__main__":

    dataset_path = Path(
        "dataset/train_images"
    )

    image_path = next(
        dataset_path.glob("*.png")
    )

    original = cv2.imread(
        str(image_path)
    )

    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    previous = preprocess_image(
        image_path
    )

    enhanced = preprocess_image_v2(
        image_path
    )

    print("Original shape:", original.shape)
    print("Previous shape:", previous.shape)
    print("Enhanced shape:", enhanced.shape)

    print("Pixel range:",
          enhanced.min(),
          enhanced.max())

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(previous)
    plt.title("Previous Preprocessing")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(enhanced)
    plt.title("CLAHE Enhancement")
    plt.axis("off")

    plt.tight_layout()

    Path("outputs").mkdir(exist_ok=True)

    plt.savefig(
        "outputs/clahe_comparison.png",
        dpi=150
    )

    plt.show()

    print("CLAHE preprocessing successful!")