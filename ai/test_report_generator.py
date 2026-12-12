import csv
import json
from copy import deepcopy
from pathlib import Path

from report_generator import (
    generate_report,
    STAGES,
    LABELS,
    DISCLAIMERS
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_FOLDER = PROJECT_ROOT / "outputs"

PREDICTION_FILE = (
    OUTPUT_FOLDER
    / "predictions"
    / "784ba52bebcc4cc5baf67544f7d7e6eb"
    / "prediction_result.json"
)

TEST_REPORT = OUTPUT_FOLDER / "report_test_summary.csv"

LANGUAGES = ["en", "kn", "hi"]

LANGUAGE_NAMES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi"
}

TEST_RESULTS = []


# Load existing prediction result
with open(
    PREDICTION_FILE,
    "r",
    encoding="utf-8"
) as file:

    BASE_RESULT = json.load(file)


# Helper function
def check(condition, message):

    if not condition:
        raise AssertionError(message)


# Run individual test
def run_test(test_name, test_function):

    test_number = len(TEST_RESULTS) + 1

    try:

        test_function()

        result = "PASS"

        error = ""

    except Exception as exception:

        result = "FAIL"

        error = str(exception)

    TEST_RESULTS.append({

        "Test_Number": test_number,

        "Test_Name": test_name,

        "Result": result,

        "Error": error
    })

    print(
        f"Test {test_number:02d}: "
        f"{test_name:<45} -> {result}"
    )

    if error:
        print(f"    Error: {error}")


# Verify saved report files
def verify_report_files(report):

    text_path = Path(report["text_file"])

    json_path = Path(report["json_file"])

    check(
        text_path.is_file(),
        "Text report is missing."
    )

    check(
        json_path.is_file(),
        "JSON report is missing."
    )

    text_content = text_path.read_text(
        encoding="utf-8"
    )

    saved_report = json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )

    check(
        bool(text_content.strip()),
        "Text report is empty."
    )

    check(
        saved_report == report,
        "Saved JSON differs from returned report."
    )

    check(
        report["report_id"] in text_content,
        "Report ID missing from text."
    )

    check(
        report["disclaimer"] in text_content,
        "Medical disclaimer missing from text."
    )

    check(
        "\ufffd" not in text_content,
        "Unicode replacement character detected."
    )

    return text_content


# Test successful reports
def test_successful_report(language, class_index):

    result = deepcopy(BASE_RESULT)

    class_names = [
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ]

    # Synthetic prediction for report testing only
    result["predicted_class"] = class_index

    result["predicted_stage"] = class_names[
        class_index
    ]

    result["model_score_percent"] = 80.0

    result["class_scores_percent"] = {

        name: 80.0 if index == class_index else 5.0

        for index, name in enumerate(class_names)
    }

    # Do not reuse a real heatmap for a synthetic stage
    result["explainable_ai"] = {}

    report = generate_report(
        result,
        language=language
    )

    check(
        report["status"] == "success",
        "Report generation failed."
    )

    check(
        report["language"] == language,
        "Incorrect report language."
    )

    check(
        report["prediction_performed"] is True,
        "Prediction status is incorrect."
    )

    check(
        report["predicted_class"] == class_index,
        "Incorrect predicted class."
    )

    check(
        report["predicted_stage"]
        == STAGES[language][class_index],
        "Incorrect translated disease stage."
    )

    check(
        report["model_score_percent"] == 80.0,
        "Incorrect model score."
    )

    check(
        len(report["class_scores_percent"]) == 5,
        "Disease class scores are missing."
    )

    check(
        report["medical_review_required"] is True,
        "Medical review flag is missing."
    )

    check(
        report["clinical_validation"] is False,
        "Incorrect clinical validation flag."
    )

    check(
        report["disclaimer"] == DISCLAIMERS[language],
        "Incorrect medical disclaimer."
    )

    text_content = verify_report_files(report)

    check(
        LABELS[language]["title"] in text_content,
        "Translated title is missing."
    )

    check(
        STAGES[language][class_index] in text_content,
        "Translated disease stage is missing."
    )


# Create synthetic blocked prediction results
def create_blocked_result(status):

    if status == "review_required":

        quality_status = "Review Required"

        issue = "Image may have low contrast."

    else:

        quality_status = "Rejected"

        issue = "Image is blank or nearly uniform."

    return {

        "status": status,

        "image_name": "synthetic_test_image.png",

        "image_quality": {

            "status": quality_status,

            "passed": False,

            "issues": [issue],

            "metrics": {},

            "clinical_validation": False
        },

        "prediction_performed": False,

        "predicted_class": None,

        "predicted_stage": None,

        "medical_review_required": True,

        "clinical_validation": False,

        "warnings": [issue]
    }


# Test blocked reports
def test_blocked_report(language, status):

    result = create_blocked_result(status)

    report = generate_report(
        result,
        language=language
    )

    check(
        report["screening_status"] == status,
        "Incorrect screening status."
    )

    check(
        report["prediction_performed"] is False,
        "Blocked image should not have a prediction."
    )

    check(
        report["predicted_class"] is None,
        "Unexpected predicted class."
    )

    check(
        report["predicted_stage"] is None,
        "Unexpected disease stage."
    )

    check(
        report["model_score_percent"] is None,
        "Unexpected model score."
    )

    check(
        report["class_scores_percent"] == {},
        "Unexpected disease class scores."
    )

    check(
        report["gradcam_overlay"] is None,
        "Unexpected Grad-CAM reference."
    )

    check(
        report["medical_review_required"] is True,
        "Medical review flag is missing."
    )

    check(
        report["clinical_validation"] is False,
        "Incorrect clinical validation flag."
    )

    text_content = verify_report_files(report)

    check(
        LABELS[language]["blocked"] in text_content,
        "Blocked prediction message is missing."
    )

    check(
        LABELS[language]["score"] + ":"
        not in text_content,
        "Model score displayed for blocked image."
    )

    check(
        LABELS[language]["stage"] + ":"
        not in text_content,
        "Disease stage displayed for blocked image."
    )


# Test doctor remarks
def test_doctor_remarks():

    sample_notes = (
        "Sample test remark: "
        "Further clinical review is recommended."
    )

    report = generate_report(

        deepcopy(BASE_RESULT),

        doctor_notes=sample_notes,

        language="en"
    )

    check(
        report["doctor_remarks"] == sample_notes,
        "Doctor remarks were not preserved."
    )

    text_content = verify_report_files(report)

    check(
        sample_notes in text_content,
        "Doctor remarks missing from text report."
    )


# Test actual Grad-CAM reference
def test_gradcam_reference():

    report = generate_report(

        deepcopy(BASE_RESULT),

        language="en"
    )

    overlay = report["gradcam_overlay"]

    check(
        bool(overlay),
        "Grad-CAM overlay reference is missing."
    )

    check(
        Path(overlay).is_file(),
        "Grad-CAM overlay file does not exist."
    )

    text_content = verify_report_files(report)

    check(
        overlay in text_content,
        "Grad-CAM reference missing from text report."
    )

    check(
        report["predicted_class"]
        == BASE_RESULT["predicted_class"],
        "Original predicted class changed."
    )

    check(
        report["model_score_percent"]
        == BASE_RESULT["model_score_percent"],
        "Original model score changed."
    )


# Test invalid language
def test_invalid_language():

    try:

        generate_report(

            deepcopy(BASE_RESULT),

            language="fr"
        )

    except ValueError:

        return

    raise AssertionError(
        "Unsupported language was accepted."
    )


# Test invalid prediction input
def test_invalid_input():

    try:

        generate_report(
            None,
            language="en"
        )

    except ValueError:

        return

    raise AssertionError(
        "Invalid prediction input was accepted."
    )


# Main testing function
def main():

    print("=" * 75)

    print("AUTOMATED MULTILINGUAL REPORT TESTING")

    print("=" * 75)

    print("\nSECTION 1: ALL DISEASE STAGES\n")

    # 15 tests: five stages in three languages
    for language in LANGUAGES:

        for class_index in range(5):

            test_name = (

                f"{LANGUAGE_NAMES[language]} "

                f"- Disease Class {class_index}"
            )

            run_test(

                test_name,

                lambda lang=language, cls=class_index:
                    test_successful_report(lang, cls)
            )

    print("\nSECTION 2: BLOCKED IMAGE REPORTS\n")

    # 6 tests: two blocked statuses in three languages
    for language in LANGUAGES:

        for status in [
            "review_required",
            "rejected"
        ]:

            test_name = (

                f"{LANGUAGE_NAMES[language]} "

                f"- {status}"
            )

            run_test(

                test_name,

                lambda lang=language, stat=status:
                    test_blocked_report(lang, stat)
            )

    print("\nSECTION 3: ADDITIONAL VALIDATION\n")

    # 4 additional tests
    run_test(
        "Doctor remarks preservation",
        test_doctor_remarks
    )

    run_test(
        "Actual Grad-CAM file reference",
        test_gradcam_reference
    )

    run_test(
        "Invalid language handling",
        test_invalid_language
    )

    run_test(
        "Invalid prediction input handling",
        test_invalid_input
    )

    # Save CSV testing report
    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(

        TEST_REPORT,

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[

                "Test_Number",

                "Test_Name",

                "Result",

                "Error"
            ]
        )

        writer.writeheader()

        writer.writerows(TEST_RESULTS)

    total = len(TEST_RESULTS)

    passed = sum(

        result["Result"] == "PASS"

        for result in TEST_RESULTS
    )

    failed = total - passed

    pass_rate = (
        passed / total * 100
        if total else 0
    )

    print("\n" + "=" * 75)

    print("FINAL REPORT GENERATOR TEST SUMMARY")

    print("=" * 75)

    print(f"Total Tests: {total}")

    print(f"Passed: {passed}")

    print(f"Failed: {failed}")

    print(f"Test Pass Rate: {pass_rate:.2f}%")

    print("\nCSV report saved:")

    print(TEST_REPORT)

    print("\n" + "=" * 75)

    if failed == 0:

        print("All selected report tests passed!")

    else:

        print("Some report tests failed.")

    print("=" * 75)

    if failed > 0:

        raise SystemExit(1)


if __name__ == "__main__":

    main()