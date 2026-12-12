import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from preprocessing import preprocess_image

IMAGE_SIZE = 300


def preprocess_image_v3(image_path):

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


# Test and compare preprocessing versions
if __name__ == "__main__":

    dataset_path = Path("dataset/train_images")
    output_path = Path("outputs")

    output_path.mkdir(exist_ok=True)

    image_path = next(dataset_path.glob("*.png"))

    original = cv2.imread(str(image_path))

    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    processed_224 = preprocess_image(image_path)

    processed_300 = preprocess_image_v3(image_path)

    print("Image name:", image_path.name)
    print("Original shape:", original.shape)
    print("224 preprocessing:", processed_224.shape)
    print("300 preprocessing:", processed_300.shape)

    print("Data type:", processed_300.dtype)

    print(
        "Pixel range:",
        processed_300.min(),
        "to",
        processed_300.max()
    )

    # Verify output shape
    assert processed_300.shape == (300, 300, 3)

    # Compare images
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(processed_224)
    plt.title("224 x 224 Image")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(processed_300)
    plt.title("300 x 300 Image")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path / "resolution_comparison.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\nHigher-resolution preprocessing successful!")
    print("Comparison image saved successfully!")