import json
import argparse
import uuid
from datetime import datetime
from pathlib import Path

if __package__:
    from .warning_translations import (
        translate_warning,
        WARNING_HEADINGS
    )
else:
    from warning_translations import (
        translate_warning,
        WARNING_HEADINGS
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_FOLDER = PROJECT_ROOT / "outputs" / "reports"

REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


# Multilingual report labels
LABELS = {

    "en": {
        "title": "Diabetic Retinopathy Screening Report",
        "report_id": "Report ID",
        "date": "Report Date",
        "image": "Image Name",
        "quality": "Image Quality",
        "status": "Screening Status",
        "model": "AI Model",
        "stage": "Predicted Stage",
        "score": "Model Score",
        "scores": "Disease Class Scores",
        "description": "Description",
        "recommendation": "Recommendation",
        "xai": "Explainable AI",
        "doctor": "Doctor Remarks",
        "pending": "Doctor review pending",
        "disclaimer": "Medical Disclaimer",
        "completed": "Prediction Completed",
        "blocked": "Prediction Not Performed",
        "issues": "Image Quality Issues",
        "unavailable": "Not available",
        "heatmap": "Grad-CAM Overlay"
    },

    "kn": {
        "title": "ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ ತಪಾಸಣಾ ವರದಿ",
        "report_id": "ವರದಿ ಸಂಖ್ಯೆ",
        "date": "ವರದಿಯ ದಿನಾಂಕ",
        "image": "ಚಿತ್ರದ ಹೆಸರು",
        "quality": "ಚಿತ್ರದ ಗುಣಮಟ್ಟ",
        "status": "ತಪಾಸಣೆಯ ಸ್ಥಿತಿ",
        "model": "AI ಮಾದರಿ",
        "stage": "ಊಹಿಸಲಾದ ರೋಗದ ಹಂತ",
        "score": "ಮಾದರಿಯ ಅಂಕ",
        "scores": "ರೋಗದ ವರ್ಗಗಳ ಅಂಕಗಳು",
        "description": "ವಿವರಣೆ",
        "recommendation": "ಶಿಫಾರಸು",
        "xai": "ವಿವರಣಾತ್ಮಕ AI",
        "doctor": "ವೈದ್ಯರ ಅಭಿಪ್ರಾಯ",
        "pending": "ವೈದ್ಯರ ಪರಿಶೀಲನೆ ಬಾಕಿಯಿದೆ",
        "disclaimer": "ವೈದ್ಯಕೀಯ ಸೂಚನೆ",
        "completed": "AI ಮುನ್ಸೂಚನೆ ಪೂರ್ಣಗೊಂಡಿದೆ",
        "blocked": "AI ಮುನ್ಸೂಚನೆ ಮಾಡಲಾಗಿಲ್ಲ",
        "issues": "ಚಿತ್ರದ ಗುಣಮಟ್ಟದ ಸಮಸ್ಯೆಗಳು",
        "unavailable": "ಲಭ್ಯವಿಲ್ಲ",
        "heatmap": "Grad-CAM ಚಿತ್ರ"
    },

    "hi": {
        "title": "डायबिटिक रेटिनोपैथी स्क्रीनिंग रिपोर्ट",
        "report_id": "रिपोर्ट संख्या",
        "date": "रिपोर्ट की तारीख",
        "image": "छवि का नाम",
        "quality": "छवि की गुणवत्ता",
        "status": "स्क्रीनिंग की स्थिति",
        "model": "AI मॉडल",
        "stage": "अनुमानित रोग चरण",
        "score": "मॉडल स्कोर",
        "scores": "रोग श्रेणी स्कोर",
        "description": "विवरण",
        "recommendation": "सिफारिश",
        "xai": "व्याख्यात्मक AI",
        "doctor": "डॉक्टर की टिप्पणी",
        "pending": "डॉक्टर की समीक्षा लंबित है",
        "disclaimer": "चिकित्सकीय सूचना",
        "completed": "AI पूर्वानुमान पूरा हुआ",
        "blocked": "AI पूर्वानुमान नहीं किया गया",
        "issues": "छवि गुणवत्ता की समस्याएँ",
        "unavailable": "उपलब्ध नहीं",
        "heatmap": "Grad-CAM छवि"
    }
}


# Disease stage translations
STAGES = {

    "en": [
        "No DR",
        "Mild DR",
        "Moderate DR",
        "Severe DR",
        "Proliferative DR"
    ],

    "kn": [
        "ರೆಟಿನೋಪತಿ ಕಾಣಿಸದ ಸ್ಥಿತಿ",
        "ಸೌಮ್ಯ ಹಂತ",
        "ಮಧ್ಯಮ ಹಂತ",
        "ತೀವ್ರ ಹಂತ",
        "ಪ್ರೊಲಿಫರೇಟಿವ್ ಹಂತ"
    ],

    "hi": [
        "रेटिनोपैथी नहीं दिखना",
        "हल्का चरण",
        "मध्यम चरण",
        "गंभीर चरण",
        "प्रोलिफेरेटिव चरण"
    ]
}


# Disease descriptions
DESCRIPTIONS = {

    "en": [
        "The model predicts no visible diabetic retinopathy.",
        "The model predicts mild diabetic retinopathy.",
        "The model predicts moderate diabetic retinopathy.",
        "The model predicts severe diabetic retinopathy.",
        "The model predicts proliferative diabetic retinopathy."
    ],

    "kn": [
        "ಮಾದರಿಯ ಪ್ರಕಾರ ರೆಟಿನೋಪತಿ ಕಾಣಿಸುತ್ತಿಲ್ಲ.",
        "ಮಾದರಿಯು ಸೌಮ್ಯ ರೆಟಿನೋಪತಿಯನ್ನು ಸೂಚಿಸುತ್ತದೆ.",
        "ಮಾದರಿಯು ಮಧ್ಯಮ ರೆಟಿನೋಪತಿಯನ್ನು ಸೂಚಿಸುತ್ತದೆ.",
        "ಮಾದರಿಯು ತೀವ್ರ ರೆಟಿನೋಪತಿಯನ್ನು ಸೂಚಿಸುತ್ತದೆ.",
        "ಮಾದರಿಯು ಪ್ರೊಲಿಫರೇಟಿವ್ ರೆಟಿನೋಪತಿಯನ್ನು ಸೂಚಿಸುತ್ತದೆ."
    ],

    "hi": [
        "मॉडल के अनुसार रेटिनोपैथी दिखाई नहीं देती।",
        "मॉडल हल्की रेटिनोपैथी का अनुमान लगाता है।",
        "मॉडल मध्यम रेटिनोपैथी का अनुमान लगाता है।",
        "मॉडल गंभीर रेटिनोपैथी का अनुमान लगाता है।",
        "मॉडल प्रोलिफेरेटिव रेटिनोपैथी का अनुमान लगाता है।"
    ]
}


# Stage-based recommendations
RECOMMENDATIONS = {

    "en": [
        "Continue regular eye screening as advised by a doctor.",
        "Consult a qualified ophthalmologist for confirmation.",
        "Arrange prompt ophthalmic evaluation.",
        "Seek prompt evaluation by an ophthalmologist.",
        "Seek urgent ophthalmic evaluation."
    ],

    "kn": [
        "ವೈದ್ಯರ ಸಲಹೆಯಂತೆ ನಿಯಮಿತ ಕಣ್ಣಿನ ತಪಾಸಣೆ ಮಾಡಿಸಿಕೊಳ್ಳಿ.",
        "ದೃಢೀಕರಣಕ್ಕಾಗಿ ಅರ್ಹ ನೇತ್ರ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "ಶೀಘ್ರವಾಗಿ ನೇತ್ರ ತಜ್ಞರಿಂದ ಪರಿಶೀಲನೆ ಮಾಡಿಸಿಕೊಳ್ಳಿ.",
        "ವಿಳಂಬ ಮಾಡದೆ ನೇತ್ರ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "ತುರ್ತಾಗಿ ನೇತ್ರ ತಜ್ಞರಿಂದ ಪರಿಶೀಲನೆ ಪಡೆಯಿರಿ."
    ],

    "hi": [
        "डॉक्टर की सलाह के अनुसार नियमित आँखों की जाँच कराएँ।",
        "पुष्टि के लिए योग्य नेत्र विशेषज्ञ से संपर्क करें।",
        "शीघ्र नेत्र परीक्षण कराएँ।",
        "बिना देरी किए नेत्र विशेषज्ञ से संपर्क करें।",
        "तत्काल नेत्र विशेषज्ञ से जाँच कराएँ।"
    ]
}


# Explainable AI descriptions
XAI_EXPLANATIONS = {

    "en": (
        "Grad-CAM highlights regions associated with "
        "the AI prediction. Retinal masking improves "
        "visualization only and does not change the "
        "AI prediction. The heatmap does not confirm "
        "actual disease lesion locations."
    ),

    "kn": (
        "Grad-CAM AI ಮುನ್ಸೂಚನೆಗೆ ಸಂಬಂಧಿಸಿದ "
        "ಚಿತ್ರದ ಪ್ರದೇಶಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. "
        "ರೆಟಿನಾ ಮಾಸ್ಕಿಂಗ್ ದೃಶ್ಯೀಕರಣವನ್ನು ಮಾತ್ರ ಸುಧಾರಿಸುತ್ತದೆ. "
        "ಇದು AI ಮುನ್ಸೂಚನೆಯನ್ನು ಬದಲಾಯಿಸುವುದಿಲ್ಲ. "
        "ಹೀಟ್‌ಮ್ಯಾಪ್ ನಿಜವಾದ ರೋಗದ ಗಾಯಗಳ ಸ್ಥಳಗಳನ್ನು "
        "ದೃಢಪಡಿಸುವುದಿಲ್ಲ."
    ),

    "hi": (
        "Grad-CAM AI पूर्वानुमान से जुड़े "
        "छवि क्षेत्रों को दिखाता है। "
        "रेटिना मास्किंग केवल दृश्य प्रस्तुति को सुधारती है। "
        "यह AI पूर्वानुमान को नहीं बदलती। "
        "हीटमैप रोग के वास्तविक घावों के स्थानों "
        "की पुष्टि नहीं करता।"
    )
}


# Medical disclaimers
DISCLAIMERS = {

    "en": (
        "This is an academic AI screening prototype, "
        "not a medical diagnosis. Model scores are not "
        "calibrated clinical confidence estimates. "
        "A qualified ophthalmologist must review the result."
    ),

    "kn": (
        "ಇದು ಶೈಕ್ಷಣಿಕ AI ತಪಾಸಣಾ ಮಾದರಿಯಾಗಿದೆ, "
        "ವೈದ್ಯಕೀಯ ರೋಗನಿರ್ಣಯವಲ್ಲ. ಮಾದರಿಯ ಅಂಕವು "
        "ವೈದ್ಯಕೀಯ ಖಚಿತತೆಯ ಮಾಪನವಲ್ಲ. "
        "ಅರ್ಹ ನೇತ್ರ ತಜ್ಞರು ಫಲಿತಾಂಶವನ್ನು ಪರಿಶೀಲಿಸಬೇಕು."
    ),

    "hi": (
        "यह एक शैक्षणिक AI स्क्रीनिंग प्रोटोटाइप है, "
        "चिकित्सकीय निदान नहीं। मॉडल स्कोर "
        "चिकित्सकीय निश्चितता का माप नहीं है। "
        "योग्य नेत्र विशेषज्ञ से समीक्षा कराएँ।"
    )
}


QUALITY_TRANSLATIONS = {

    "en": {
        "Passed": "Passed",
        "Review Required": "Review Required",
        "Rejected": "Rejected"
    },

    "kn": {
        "Passed": "ಉತ್ತೀರ್ಣ",
        "Review Required": "ಪರಿಶೀಲನೆ ಅಗತ್ಯ",
        "Rejected": "ತಿರಸ್ಕರಿಸಲಾಗಿದೆ"
    },

    "hi": {
        "Passed": "स्वीकृत",
        "Review Required": "समीक्षा आवश्यक",
        "Rejected": "अस्वीकृत"
    }
}


BLOCKED_RECOMMENDATIONS = {

    "en": {
        "review_required": (
            "Request qualified review or upload "
            "a clearer retinal image."
        ),
        "rejected": "Upload a valid retinal image."
    },

    "kn": {
        "review_required": (
            "ತಜ್ಞರ ಪರಿಶೀಲನೆ ಪಡೆಯಿರಿ ಅಥವಾ "
            "ಸ್ಪಷ್ಟವಾದ ರೆಟಿನಾ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
        ),
        "rejected": (
            "ಸರಿಯಾದ ರೆಟಿನಾ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
        )
    },

    "hi": {
        "review_required": (
            "विशेषज्ञ से समीक्षा कराएँ या "
            "स्पष्ट रेटिना छवि अपलोड करें।"
        ),
        "rejected": "मान्य रेटिना छवि अपलोड करें।"
    }
}


BLOCKED_DESCRIPTIONS = {

    "en": (
        "No AI prediction was performed. "
        "This result does not rule out diabetic retinopathy."
    ),

    "kn": (
        "AI ಮುನ್ಸೂಚನೆ ಮಾಡಲಾಗಿಲ್ಲ. "
        "ಈ ಫಲಿತಾಂಶವು ರೆಟಿನೋಪತಿ ಇಲ್ಲವೆಂದು ದೃಢಪಡಿಸುವುದಿಲ್ಲ."
    ),

    "hi": (
        "AI पूर्वानुमान नहीं किया गया। "
        "यह परिणाम रेटिनोपैथी न होने की पुष्टि नहीं करता।"
    )
}


# Main reusable report generation function
def generate_report(
    ai_result,
    doctor_notes="",
    language="en"
):

    if language not in LABELS:
        raise ValueError(
            "Supported languages: en, kn, hi"
        )

    if not isinstance(ai_result, dict):
        raise ValueError(
            "AI result must be a dictionary."
        )

    if not isinstance(doctor_notes, str):
        raise ValueError(
            "Doctor notes must be text."
        )

    status = ai_result.get("status")

    if status not in [
        "success",
        "review_required",
        "rejected"
    ]:
        raise ValueError(
            "Unsupported prediction status."
        )

    labels = LABELS[language]

    report_id = uuid.uuid4().hex

    report_date = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    quality = ai_result.get("image_quality", {})

    quality_status = quality.get(
        "status",
        "Unknown"
    )

    translated_quality = QUALITY_TRANSLATIONS[
        language
    ].get(
        quality_status,
        labels["unavailable"]
    )

    prediction_performed = (
        status == "success"
    )

    if prediction_performed:

        if quality_status != "Passed":
            raise ValueError(
                "Successful prediction requires "
                "passed image quality."
            )

        if ai_result.get("prediction_performed") is False:
            raise ValueError(
                "Inconsistent prediction status."
            )

        predicted_class = ai_result.get(
            "predicted_class"
        )

        if (
            type(predicted_class) is not int
            or predicted_class not in range(5)
        ):
            raise ValueError(
                "Invalid predicted disease class."
            )

        model_score = float(
            ai_result["model_score_percent"]
        )

        if not 0 <= model_score <= 100:
            raise ValueError(
                "Invalid model score."
            )

        predicted_stage = STAGES[
            language
        ][predicted_class]

        description = DESCRIPTIONS[
            language
        ][predicted_class]

        recommendation = RECOMMENDATIONS[
            language
        ][predicted_class]

        xai = ai_result.get(
            "explainable_ai",
            {}
        )

        class_scores = ai_result.get(
            "class_scores_percent",
            {}
        )

        translated_scores = {}

        original_names = [
            "No DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative DR"
        ]

        for index, name in enumerate(original_names):

            if name in class_scores:

                translated_scores[
                    STAGES[language][index]
                ] = class_scores[name]

        screening_status = labels["completed"]

        xai_explanation = XAI_EXPLANATIONS[
            language
        ]

        heatmap_path = xai.get(
            "masked_overlay"
        )

    else:

        predicted_class = None

        predicted_stage = None

        model_score = None

        translated_scores = {}

        screening_status = labels["blocked"]

        description = BLOCKED_DESCRIPTIONS[
            language
        ]

        recommendation = BLOCKED_RECOMMENDATIONS[
            language
        ][status]

        xai_explanation = None

        heatmap_path = None

    doctor_remarks = (
        doctor_notes.strip()
        if doctor_notes.strip()
        else labels["pending"]
    )

    # Structured report
    report = {

        "status": "success",

        "report_id": report_id,

        "report_date": report_date,

        "language": language,

        "prediction_id": ai_result.get(
            "prediction_id"
        ),

        "image_name": ai_result.get(
            "image_name",
            "Unknown"
        ),

        "screening_status": status,

        "prediction_performed": prediction_performed,

        "image_quality_status": quality_status,

        "image_quality": quality,

        "model_name": ai_result.get(
            "model_name"
        ),

        "predicted_class": predicted_class,

        "predicted_stage": predicted_stage,

        "model_score_percent": model_score,

        "class_scores_percent": translated_scores,

        "description": description,

        "recommendation": recommendation,

        "explainable_ai": xai_explanation,

        "gradcam_overlay": heatmap_path,

        "doctor_remarks": doctor_remarks,

        "warnings": ai_result.get(
            "warnings",
            []
        ),

        "medical_review_required": True,

        "clinical_validation": False,

        "disclaimer": DISCLAIMERS[language]
    }

    # Generate readable text report
    lines = [

        "=" * 60,

        labels["title"],

        "=" * 60,

        f'{labels["report_id"]}: {report_id}',

        f'{labels["date"]}: {report_date}',

        f'{labels["image"]}: {report["image_name"]}',

        f'{labels["quality"]}: {translated_quality}',

        f'{labels["status"]}: {screening_status}'
    ]

    if prediction_performed:

        lines.extend([

            "",

            f'{labels["model"]}: '
            f'{report["model_name"]}',

            f'{labels["stage"]}: {predicted_stage}',

            f'{labels["score"]}: {model_score:.2f}%',

            "",

            labels["scores"]
        ])

        for stage, score in translated_scores.items():

            lines.append(
                f"{stage}: {score:.2f}%"
            )

        lines.extend([

            "",

            labels["xai"],

            xai_explanation,

            "",

            f'{labels["heatmap"]}: '
            f'{heatmap_path or labels["unavailable"]}'
        ])

    if quality.get("issues"):

        lines.extend([

            "",

            labels["issues"]
        ])

        for issue in quality["issues"]:

            lines.append(f"- {translate_warning(issue, language)}")

    quality_issues = quality.get("issues", [])

    unique_warnings = list(dict.fromkeys(
        warning
        for warning in report["warnings"]
        if warning not in quality_issues
    ))

    if unique_warnings:

        lines.extend(["", WARNING_HEADINGS[language]])

        for warning in unique_warnings:

            lines.append(f"- {translate_warning(warning, language)}")

    lines.extend([

        "",

        labels["description"],

        description,

        "",

        labels["recommendation"],

        recommendation,

        "",

        labels["doctor"],

        doctor_remarks,

        "",

        labels["disclaimer"],

        DISCLAIMERS[language],

        "=" * 60
    ])

    report_text = "\n".join(lines)

    # Create a separate folder for each report
    report_directory = REPORT_FOLDER / report_id

    report_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    text_path = (
        report_directory / f"screening_report_{language}.txt"
    )

    json_path = (
        report_directory / f"screening_report_{language}.json"
    )

    report["text_file"] = str(text_path)

    report["json_file"] = str(json_path)

    text_path.write_text(
        report_text,
        encoding="utf-8"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return report


# Terminal testing
def main():

    parser = argparse.ArgumentParser(
        description="Multilingual DR Report Generator"
    )

    parser.add_argument(
        "prediction_file",
        help="Path to prediction result JSON"
    )

    parser.add_argument(
        "--language",
        choices=["en", "kn", "hi"],
        default="en"
    )

    parser.add_argument(
        "--doctor-notes",
        default=""
    )

    args = parser.parse_args()

    try:

        prediction_path = Path(
            args.prediction_file
        )

        with open(
            prediction_path,
            "r",
            encoding="utf-8"
        ) as file:

            ai_result = json.load(file)

        report = generate_report(

            ai_result,

            doctor_notes=args.doctor_notes,

            language=args.language
        )

        print("\n" + "=" * 60)

        print("AUTOMATIC REPORT GENERATION")

        print("=" * 60)

        print(
            Path(report["text_file"]).read_text(
                encoding="utf-8"
            )
        )

        print("\nReport generated successfully!")

        print("\nText report saved:")

        print(report["text_file"])

        print("\nJSON report saved:")

        print(report["json_file"])

    except Exception as error:

        print("\nReport generation failed:")

        print(error)

        raise SystemExit(1)


if __name__ == "__main__":

    main()