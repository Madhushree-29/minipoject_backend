import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from image_quality import check_image_quality


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_IMAGE = (
    PROJECT_ROOT
    / "dataset"
    / "train_images"
    / "3580a545016d.png"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "outputs"
    / "quality_test_images"
)

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def save_image(filename, image):
    path = OUTPUT_FOLDER / filename

    if not cv2.imwrite(str(path), image):
        raise IOError(f"Unable to save image: {path}")

    return path


def generate_test_images():

    image = cv2.imread(str(SOURCE_IMAGE))

    if image is None:
        raise ValueError("Unable to read source image.")

    test_images = []

    # 1. Original image - control test
    test_images.append(
        ("Original Image", SOURCE_IMAGE, "Passed")
    )

    # 2. Artificially blurred image
    blurred = cv2.GaussianBlur(
        image, (151, 151), 40
    )

    path = save_image("blurred_image.png", blurred)

    test_images.append(
        ("Blurred Image", path, "Review Required")
    )

    # 3. Very dark image
    dark = np.clip(
        image.astype(np.float32) * 0.15,
        0,
        255
    ).astype(np.uint8)

    path = save_image("dark_image.png", dark)

    test_images.append(
        ("Dark Image", path, "Review Required")
    )

    # 4. Overexposed image
    overexposed = np.clip(
        image.astype(np.float32) * 0.2 + 230,
        0,
        255
    ).astype(np.uint8)

    path = save_image(
        "overexposed_image.png",
        overexposed
    )

    test_images.append(
        ("Overexposed Image", path, "Review Required")
    )

    # 5. Low-contrast image
    low_contrast = np.clip(
        image.astype(np.float32) * 0.15 + 100,
        0,
        255
    ).astype(np.uint8)

    path = save_image(
        "low_contrast_image.png",
        low_contrast
    )

    test_images.append(
        ("Low Contrast Image", path, "Review Required")
    )

    # 6. Low-resolution image
    low_resolution = cv2.resize(
        image,
        (50, 50),
        interpolation=cv2.INTER_AREA
    )

    path = save_image(
        "low_resolution_image.png",
        low_resolution
    )

    test_images.append(
        ("Low Resolution Image", path, "Rejected")
    )

    # 7. Blank image
    blank = np.zeros(
        (300, 300, 3),
        dtype=np.uint8
    )

    path = save_image("blank_image.png", blank)

    test_images.append(
        ("Blank Image", path, "Rejected")
    )

    # 8. Corrupted image
    corrupted_path = OUTPUT_FOLDER / "corrupted_image.png"

    corrupted_path.write_bytes(
        b"This is not a valid image file."
    )

    test_images.append(
        ("Corrupted Image", corrupted_path, "Rejected")
    )

    return test_images


def main():

    print("\n" + "=" * 65)
    print("AUTOMATED IMAGE QUALITY TESTING")
    print("=" * 65)

    test_images = generate_test_images()

    results = []

    for test_name, image_path, expected in test_images:

        result = check_image_quality(image_path)

        actual = result["status"]
        matched = actual == expected

        print("\n" + "-" * 65)
        print("Test:", test_name)
        print("Expected Status:", expected)
        print("Actual Status:", actual)

        print(
            "Test Result:",
            "PASS" if matched else "CHECK REQUIRED"
        )

        print("Quality Issues:")

        if result["issues"]:
            for issue in result["issues"]:
                print("-", issue)
        else:
            print("- No preliminary quality issues detected.")

        metrics = result.get("metrics", {})

        results.append({
            "Test": test_name,
            "Image": image_path.name,
            "Expected_Status": expected,
            "Actual_Status": actual,
            "Test_Result": (
                "PASS" if matched else "CHECK REQUIRED"
            ),
            "Brightness": metrics.get("brightness"),
            "Contrast": metrics.get("contrast"),
            "Blur_Score": metrics.get("blur_score"),
            "Issues": "; ".join(result["issues"])
        })

    df = pd.DataFrame(results)

    report_path = (
        PROJECT_ROOT
        / "outputs"
        / "image_quality_test_report.csv"
    )

    df.to_csv(report_path, index=False)

    passed_tests = int(
        (df["Test_Result"] == "PASS").sum()
    )

    total_tests = len(df)

    print("\n" + "=" * 65)
    print("FINAL TEST SUMMARY")
    print("=" * 65)

    print(
        df[
            [
                "Test",
                "Expected_Status",
                "Actual_Status",
                "Test_Result"
            ]
        ].to_string(index=False)
    )

    print("\nTotal Tests:", total_tests)
    print("Passed Tests:", passed_tests)
    print("Tests Requiring Review:", total_tests - passed_tests)

    print(
        "Expected Status Match Rate:",
        f"{passed_tests / total_tests * 100:.2f}%"
    )

    print("\nTest Images Saved:", OUTPUT_FOLDER)
    print("Test Report Saved:", report_path)

    print("\nArtificial image quality testing completed!")
    print("=" * 65)


if __name__ == "__main__":
    main()