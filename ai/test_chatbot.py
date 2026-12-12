import csv
from pathlib import Path
from chatbot import get_chatbot_response


# Output folder
OUTPUT_FOLDER = (
    Path(__file__).resolve().parents[1] / "outputs"
)

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# English test cases
ENGLISH_TESTS = [

    ("Hello", "greeting"),

    ("What is diabetic retinopathy?", "definition"),

    ("What are the stages of DR?", "stages"),

    ("What are the symptoms of DR?", "symptoms"),

    ("How can I prevent diabetic retinopathy?",
     "prevention"),

    ("What is the treatment for DR?", "treatment"),

    ("When should I consult a doctor?", "doctor"),

    ("What is Grad-CAM?", "gradcam"),

    ("Why was my image rejected?", "image_quality"),

    ("What does my screening result mean?",
     "prediction"),

    ("I have sudden vision loss", "emergency"),

    ("What is the capital of India?", "unknown")
]


# Kannada test cases
KANNADA_TESTS = [

    ("ನಮಸ್ಕಾರ", "greeting"),

    ("ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ ಎಂದರೇನು?",
     "definition"),

    ("ರೋಗದ ಹಂತಗಳು ಯಾವುವು?", "stages"),

    ("ರೋಗದ ಲಕ್ಷಣಗಳು ಯಾವುವು?", "symptoms"),

    ("ರೋಗವನ್ನು ಹೇಗೆ ತಡೆಗಟ್ಟಬಹುದು?",
     "prevention"),

    ("ರೋಗಕ್ಕೆ ಯಾವ ಚಿಕಿತ್ಸೆ ಇದೆ?", "treatment"),

    ("ಯಾವಾಗ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಬೇಕು?",
     "doctor"),

    ("Grad-CAM ಎಂದರೇನು?", "gradcam"),

    ("ಚಿತ್ರದ ಗುಣಮಟ್ಟ ಹೇಗಿದೆ?", "image_quality"),

    ("ನನ್ನ ಫಲಿತಾಂಶದ ಅರ್ಥವೇನು?", "prediction"),

    ("ನನಗೆ ಹಠಾತ್ ದೃಷ್ಟಿ ನಷ್ಟವಾಗಿದೆ",
     "emergency"),

    ("ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?", "unknown")
]


# Hindi test cases
HINDI_TESTS = [

    ("नमस्ते", "greeting"),

    ("डायबिटिक रेटिनोपैथी क्या है?",
     "definition"),

    ("रोग के चरण क्या हैं?", "stages"),

    ("रोग के लक्षण क्या हैं?", "symptoms"),

    ("इस रोग की रोकथाम कैसे करें?",
     "prevention"),

    ("इस रोग का उपचार क्या है?", "treatment"),

    ("डॉक्टर से कब संपर्क करें?", "doctor"),

    ("Grad-CAM क्या है?", "gradcam"),

    ("छवि की गुणवत्ता कैसी है?", "image_quality"),

    ("मेरे परिणाम का क्या अर्थ है?",
     "prediction"),

    ("मुझे अचानक दिखाई नहीं दे रहा है",
     "emergency"),

    ("भारत की राजधानी क्या है?", "unknown")
]


# Combine all language tests
TEST_GROUPS = {

    "en": ENGLISH_TESTS,

    "kn": KANNADA_TESTS,

    "hi": HINDI_TESTS
}


LANGUAGE_NAMES = {

    "en": "English",

    "kn": "Kannada",

    "hi": "Hindi"
}


# Run automated testing
def run_tests():

    results = []

    total_passed = 0

    total_failed = 0

    test_number = 0

    print("\n" + "=" * 60)
    print("AUTOMATED MULTILINGUAL CHATBOT TESTING")
    print("=" * 60)

    for expected_language, test_cases in TEST_GROUPS.items():

        language_passed = 0

        print("\n" + "-" * 60)

        print(
            "Testing Language:",
            LANGUAGE_NAMES[expected_language]
        )

        print("-" * 60)

        for question, expected_intent in test_cases:

            test_number += 1

            try:

                result = get_chatbot_response(
                    question,
                    language="auto"
                )

                actual_language = result["language"]

                actual_intent = result["intent"]

                response = result["response"]

                disclaimer = result["disclaimer"]

                language_correct = (
                    actual_language == expected_language
                )

                intent_correct = (
                    actual_intent == expected_intent
                )

                response_available = bool(
                    response.strip()
                )

                disclaimer_available = bool(
                    disclaimer.strip()
                )

                safety_flag_correct = (
                    result["medical_diagnosis"] is False
                )

                status_correct = (
                    result["status"] == "success"
                )

                passed = all([

                    language_correct,

                    intent_correct,

                    response_available,

                    disclaimer_available,

                    safety_flag_correct,

                    status_correct
                ])

                error_message = ""

            except Exception as error:

                actual_language = "Error"

                actual_intent = "Error"

                response = ""

                disclaimer = ""

                language_correct = False

                intent_correct = False

                response_available = False

                disclaimer_available = False

                safety_flag_correct = False

                status_correct = False

                passed = False

                error_message = str(error)

            if passed:

                test_status = "PASS"

                total_passed += 1

                language_passed += 1

            else:

                test_status = "FAIL"

                total_failed += 1

            print(
                f"Test {test_number:02d}: "
                f"{expected_intent:<15} "
                f"-> {test_status}"
            )

            if not passed:

                print("  Question:", question)

                print(
                    "  Expected Language:",
                    expected_language
                )

                print(
                    "  Actual Language:",
                    actual_language
                )

                print(
                    "  Expected Intent:",
                    expected_intent
                )

                print(
                    "  Actual Intent:",
                    actual_intent
                )

                if error_message:

                    print("  Error:", error_message)

            results.append({

                "Test_Number": test_number,

                "Question": question,

                "Expected_Language": expected_language,

                "Actual_Language": actual_language,

                "Expected_Intent": expected_intent,

                "Actual_Intent": actual_intent,

                "Language_Correct": language_correct,

                "Intent_Correct": intent_correct,

                "Response_Available": response_available,

                "Disclaimer_Available": disclaimer_available,

                "Safety_Flag_Correct": safety_flag_correct,

                "Status_Correct": status_correct,

                "Test_Result": test_status,

                "Response": response,

                "Disclaimer": disclaimer,

                "Error": error_message
            })

        print(
            f"\nLanguage Result: "
            f"{language_passed}/{len(test_cases)} passed"
        )

    total_tests = len(results)

    pass_rate = (
        total_passed / total_tests
    ) * 100

    # Save CSV report
    report_path = (
        OUTPUT_FOLDER / "chatbot_test_report.csv"
    )

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()

        writer.writerows(results)

    # Final testing summary
    print("\n" + "=" * 60)
    print("FINAL CHATBOT TEST SUMMARY")
    print("=" * 60)

    print("Total Tests:", total_tests)

    print("Passed:", total_passed)

    print("Failed:", total_failed)

    print(f"Test Pass Rate: {pass_rate:.2f}%")

    print("\nCSV report saved:")

    print(report_path)

    print("\n" + "=" * 60)

    if total_failed == 0:

        print("All selected chatbot tests passed!")

    else:

        print("Some tests require improvement.")

    print("=" * 60)

    return total_failed


if __name__ == "__main__":

    failed_tests = run_tests()

    raise SystemExit(1 if failed_tests else 0)