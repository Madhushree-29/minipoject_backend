import cv2
import numpy as np
import json
import argparse

from pathlib import Path


# Preliminary quality thresholds
MIN_RESOLUTION = 100
MIN_BRIGHTNESS = 35
MAX_BRIGHTNESS = 220
MIN_CONTRAST = 15
MIN_BLUR_SCORE = 20

SUPPORTED_FORMATS = [
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp"
]


# Create a quality result
def rejected_result(message):

    return {
        "status": "Rejected",
        "passed": False,
        "issues": [message],
        "metrics": {},
        "clinical_validation": False
    }


# Main image quality function
def check_image_quality(image_path):

    image_path = Path(image_path)

    # 1. Check file existence
    if not image_path.is_file():

        return rejected_result(
            "Image file does not exist."
        )

    # 2. Check file format
    if image_path.suffix.lower() not in SUPPORTED_FORMATS:

        return rejected_result(
            "Unsupported image format."
        )

    # 3. Check corrupted images
    image = cv2.imread(str(image_path))

    if image is None:

        return rejected_result(
            "Image is corrupted or unreadable."
        )

    # 4. Check resolution
    height, width = image.shape[:2]

    if (
        width < MIN_RESOLUTION
        or height < MIN_RESOLUTION
    ):

        return rejected_result(
            "Image resolution is too small."
        )

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # 5. Check blank image
    if np.std(gray) < 2:

        return rejected_result(
            "Image is blank or nearly uniform."
        )

    # Remove dark background approximately
    foreground = np.uint8(gray > 10) * 255

    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:

        return rejected_result(
            "No visible foreground region detected."
        )

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    mask = np.zeros_like(gray)

    cv2.drawContours(
        mask,
        [largest_contour],
        -1,
        255,
        thickness=cv2.FILLED
    )

    # Calculate foreground coverage
    coverage = float(
        np.mean(mask > 0) * 100
    )

    if coverage < 10:

        return rejected_result(
            "Visible foreground region is too small."
        )

    # Crop foreground region
    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    cropped_gray = gray[
        y:y + h,
        x:x + w
    ]

    cropped_mask = mask[
        y:y + h,
        x:x + w
    ]

    # Standardize size for quality measurements
    resized_gray = cv2.resize(
        cropped_gray,
        (300, 300),
        interpolation=cv2.INTER_AREA
    )

    resized_mask = cv2.resize(
        cropped_mask,
        (300, 300),
        interpolation=cv2.INTER_NEAREST
    )

    valid_pixels = resized_gray[
        resized_mask > 0
    ]

    if valid_pixels.size == 0:

        return rejected_result(
            "Unable to measure image quality."
        )

    # 6. Brightness measurement
    brightness = float(
        np.mean(valid_pixels)
    )

    # 7. Contrast measurement
    contrast = float(
        np.std(valid_pixels)
    )

    # 8. Blur measurement
    laplacian = cv2.Laplacian(
        resized_gray,
        cv2.CV_64F
    )

    # Reduce artificial boundary effects
    kernel = np.ones(
        (7, 7),
        dtype=np.uint8
    )

    inner_mask = cv2.erode(
        resized_mask,
        kernel,
        iterations=1
    )

    valid_laplacian = laplacian[
        inner_mask > 0
    ]

    if valid_laplacian.size == 0:

        return rejected_result(
            "Unable to calculate blur score."
        )

    blur_score = float(
        np.var(valid_laplacian)
    )

    # 9. Exposure measurements
    dark_pixels = float(
        np.mean(valid_pixels < 30) * 100
    )

    bright_pixels = float(
        np.mean(valid_pixels > 240) * 100
    )

    # Identify quality issues
    issues = []

    if brightness < MIN_BRIGHTNESS:

        issues.append(
            "Image may be too dark."
        )

    if brightness > MAX_BRIGHTNESS:

        issues.append(
            "Image may be overexposed."
        )

    if contrast < MIN_CONTRAST:

        issues.append(
            "Image may have low contrast."
        )

    if blur_score < MIN_BLUR_SCORE:

        issues.append(
            "Image may be blurry."
        )

    if dark_pixels > 70:

        issues.append(
            "Large dark region detected."
        )

    if bright_pixels > 30:

        issues.append(
            "Large overexposed region detected."
        )

    # Determine quality status
    if len(issues) == 0:

        status = "Passed"
        passed = True

    else:

        status = "Review Required"
        passed = False

    # Structured quality result
    result = {

        "image_name": image_path.name,

        "status": status,

        "passed": passed,

        "metrics": {

            "width": int(width),

            "height": int(height),

            "brightness": round(
                brightness, 2
            ),

            "contrast": round(
                contrast, 2
            ),

            "blur_score": round(
                blur_score, 2
            ),

            "foreground_coverage_percent":
                round(coverage, 2),

            "dark_pixels_percent":
                round(dark_pixels, 2),

            "bright_pixels_percent":
                round(bright_pixels, 2)
        },

        "issues": issues,

        "clinical_validation": False,

        "disclaimer":
            "These are preliminary image quality "
            "checks. They do not confirm retinal "
            "image identity or clinical suitability."
    }

    return result


# Terminal testing
def main():

    parser = argparse.ArgumentParser(
        description="Retinal Image Quality Validation"
    )

    parser.add_argument(
        "image",
        help="Path to the image"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("IMAGE QUALITY VALIDATION")
    print("=" * 60)

    result = check_image_quality(
        args.image
    )

    print("\nImage:", args.image)

    print("Quality Status:", result["status"])

    print("\nQUALITY METRICS")

    for name, value in result["metrics"].items():

        print(f"{name}: {value}")

    print("\nQUALITY ISSUES")

    if result["issues"]:

        for issue in result["issues"]:

            print("-", issue)

    else:

        print("No preliminary quality issues detected.")

    print("\nSTRUCTURED RESULT")

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 60)
    print("Image quality check completed!")
    print("=" * 60)


if __name__ == "__main__":

    main()