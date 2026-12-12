import re
import json
import argparse
import unicodedata


SUPPORTED_LANGUAGES = {
    "en": "English",
    "kn": "Kannada",
    "hi": "Hindi"
}


# Normalize user input
def normalize_text(text):

    text = unicodedata.normalize("NFKC", text)
    text = text.lower().strip()
    text = re.sub(r"[?!.,;:]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text


# Detect input language
def detect_language(text):

    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn"

    if re.search(r"[\u0900-\u097F]", text):
        return "hi"

    return "en"


# Multilingual intent keywords
INTENTS = {

    "emergency": [
        "sudden vision loss",
        "suddenly cannot see",
        "sudden blindness",
        "sudden loss of vision",
        "curtain over vision",
        "ಹಠಾತ್ ದೃಷ್ಟಿ ನಷ್ಟ",
        "ಅಚಾನಕ್ ದೃಷ್ಟಿ ನಷ್ಟ",
        "अचानक दिखाई नहीं",
        "अचानक दृष्टि चली गई"
    ],

    "image_quality": [
        "image quality", "rejected",
        "blur", "contrast", "upload",
        "review required",
        "ಚಿತ್ರದ ಗುಣಮಟ್ಟ", "ಅಸ್ಪಷ್ಟ",
        "ಚಿತ್ರ ತಿರಸ್ಕಾರ",
        "छवि की गुणवत्ता", "धुंधली",
        "अपलोड", "अस्वीकृत"
    ],

    "gradcam": [
        "grad-cam", "gradcam",
        "heatmap", "heat map",
        "explainable ai", "xai",
        "ಹೀಟ್‌ಮ್ಯಾಪ್",
        "हीटमैप"
    ],

    "stages": [
        "stages", "severity",
        "mild", "moderate", "severe",
        "proliferative", "no dr",
        "ಹಂತ", "ತೀವ್ರತೆ",
        "चरण", "गंभीरता"
    ],

    "symptoms": [
        "symptoms", "signs",
        "floaters", "vision problems",
        "ಲಕ್ಷಣ", "ದೃಷ್ಟಿ ಸಮಸ್ಯೆ",
        "लक्षण", "दृष्टि समस्या"
    ],

    "prevention": [
        "prevent", "prevention",
        "reduce risk", "control",
        "ತಡೆಗಟ್ಟುವಿಕೆ", "ತಡೆಗಟ್ಟ",
        "ನಿಯಂತ್ರಣ",
        "बचाव", "रोकथाम", "नियंत्रण"
    ],

    "treatment": [
        "treatment", "medicine",
        "cure", "surgery", "laser",
        "ಚಿಕಿತ್ಸೆ", "ಔಷಧಿ",
        "इलाज", "उपचार", "दवा"
    ],

    "doctor": [
        "doctor", "consult",
        "ophthalmologist", "specialist",
        "ವೈದ್ಯ", "ನೇತ್ರ ತಜ್ಞ",
        "डॉक्टर", "विशेषज्ञ"
    ],

    "prediction": [
        "prediction", "result",
        "model score", "confidence",
        "accuracy", "screening result",
        "ಫಲಿತಾಂಶ", "ಮುನ್ಸೂಚನೆ",
        "परिणाम", "पूर्वानुमान"
    ],

    "definition": [
        "diabetic retinopathy",
        "what is dr", "retinopathy",
        "ಮಧುಮೇಹ ರೆಟಿನೋಪತಿ",
        "ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ",
        "डायबिटिक रेटिनोपैथी",
        "मधुमेह रेटिनोपैथी"
    ],

    "greeting": [
        "hello", "hi", "hey",
        "good morning",
        "ನಮಸ್ಕಾರ", "ಹಲೋ",
        "नमस्ते", "नमस्कार"
    ]
}


# Multilingual response database
RESPONSES = {

    "greeting": {

        "en": (
            "Hello! I am your diabetic retinopathy "
            "screening assistant. You can ask me about "
            "DR, symptoms, stages, prevention, "
            "image quality and Grad-CAM."
        ),

        "kn": (
            "ನಮಸ್ಕಾರ! ನಾನು ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ "
            "ತಪಾಸಣೆಯ ಸಹಾಯಕ. ರೋಗದ ಲಕ್ಷಣಗಳು, "
            "ಹಂತಗಳು, ತಡೆಗಟ್ಟುವಿಕೆ ಮತ್ತು ಚಿತ್ರದ "
            "ಗುಣಮಟ್ಟದ ಬಗ್ಗೆ ಕೇಳಬಹುದು."
        ),

        "hi": (
            "नमस्ते! मैं डायबिटिक रेटिनोपैथी "
            "स्क्रीनिंग सहायक हूँ। आप लक्षणों, "
            "चरणों, बचाव और छवि की गुणवत्ता "
            "के बारे में पूछ सकते हैं।"
        )
    },

    "definition": {

        "en": (
            "Diabetic retinopathy is an eye condition "
            "caused by diabetes that damages blood "
            "vessels in the retina. Regular eye "
            "screening helps detect it early."
        ),

        "kn": (
            "ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ ಮಧುಮೇಹದಿಂದ "
            "ಕಣ್ಣಿನ ರೆಟಿನಾದ ರಕ್ತನಾಳಗಳಿಗೆ ಹಾನಿಯಾಗುವ "
            "ಸ್ಥಿತಿಯಾಗಿದೆ. ನಿಯಮಿತ ಕಣ್ಣಿನ ತಪಾಸಣೆ "
            "ಆರಂಭಿಕ ಪತ್ತೆಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ."
        ),

        "hi": (
            "डायबिटिक रेटिनोपैथी मधुमेह के कारण "
            "रेटिना की रक्त वाहिकाओं को नुकसान "
            "पहुँचाने वाली स्थिति है। नियमित "
            "आँखों की जाँच से शुरुआती पहचान "
            "में मदद मिलती है।"
        )
    },

    "stages": {

        "en": (
            "Our AI model classifies retinal images "
            "into five categories:\n"
            "0. No DR\n"
            "1. Mild DR\n"
            "2. Moderate DR\n"
            "3. Severe DR\n"
            "4. Proliferative DR\n"
            "An eye specialist must confirm "
            "the actual disease stage."
        ),

        "kn": (
            "ನಮ್ಮ AI ಮಾದರಿಯ ಐದು ವರ್ಗಗಳು:\n"
            "0. ರೆಟಿನೋಪತಿ ಕಾಣಿಸದ ಸ್ಥಿತಿ\n"
            "1. ಸೌಮ್ಯ ಹಂತ\n"
            "2. ಮಧ್ಯಮ ಹಂತ\n"
            "3. ತೀವ್ರ ಹಂತ\n"
            "4. ಪ್ರೊಲಿಫರೇಟಿವ್ ಹಂತ\n"
            "ನಿಜವಾದ ಹಂತವನ್ನು ನೇತ್ರ ತಜ್ಞರು "
            "ದೃಢಪಡಿಸಬೇಕು."
        ),

        "hi": (
            "हमारे AI मॉडल की पाँच श्रेणियाँ हैं:\n"
            "0. रेटिनोपैथी नहीं दिखना\n"
            "1. हल्का चरण\n"
            "2. मध्यम चरण\n"
            "3. गंभीर चरण\n"
            "4. प्रोलिफेरेटिव चरण\n"
            "वास्तविक चरण की पुष्टि नेत्र "
            "विशेषज्ञ द्वारा की जानी चाहिए।"
        )
    },

    "symptoms": {

        "en": (
            "Early diabetic retinopathy may have "
            "no symptoms. Later symptoms can include "
            "blurred vision, dark floating spots "
            "and vision loss. Regular eye examinations "
            "are important even without symptoms."
        ),

        "kn": (
            "ಆರಂಭಿಕ ಹಂತದಲ್ಲಿ ಯಾವುದೇ ಲಕ್ಷಣಗಳು "
            "ಇಲ್ಲದಿರಬಹುದು. ನಂತರ ಮಸುಕಾದ ದೃಷ್ಟಿ, "
            "ಕಣ್ಣ ಮುಂದೆ ತೇಲುವ ಕಪ್ಪು ಚುಕ್ಕೆಗಳು "
            "ಮತ್ತು ದೃಷ್ಟಿ ನಷ್ಟ ಉಂಟಾಗಬಹುದು. "
            "ನಿಯಮಿತ ಕಣ್ಣಿನ ತಪಾಸಣೆ ಮುಖ್ಯ."
        ),

        "hi": (
            "शुरुआती अवस्था में कोई लक्षण नहीं "
            "हो सकते हैं। बाद में धुंधली दृष्टि, "
            "तैरते हुए काले धब्बे और दृष्टि हानि "
            "हो सकती है। नियमित जाँच जरूरी है।"
        )
    },

    "prevention": {

        "en": (
            "Managing blood sugar, blood pressure "
            "and cholesterol with medical guidance, "
            "regular eye examinations, physical "
            "activity and avoiding smoking can help "
            "reduce the risk of diabetic retinopathy "
            "or its progression."
        ),

        "kn": (
            "ವೈದ್ಯರ ಮಾರ್ಗದರ್ಶನದಲ್ಲಿ ರಕ್ತದ ಸಕ್ಕರೆ, "
            "ರಕ್ತದೊತ್ತಡ ಮತ್ತು ಕೊಲೆಸ್ಟ್ರಾಲ್ "
            "ನಿಯಂತ್ರಿಸುವುದು, ನಿಯಮಿತ ಕಣ್ಣಿನ ತಪಾಸಣೆ, "
            "ವ್ಯಾಯಾಮ ಮತ್ತು ಧೂಮಪಾನ ತಪ್ಪಿಸುವುದು "
            "ಅಪಾಯವನ್ನು ಕಡಿಮೆ ಮಾಡಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ."
        ),

        "hi": (
            "चिकित्सकीय मार्गदर्शन में रक्त शर्करा, "
            "रक्तचाप और कोलेस्ट्रॉल नियंत्रित रखना, "
            "नियमित आँखों की जाँच, व्यायाम और "
            "धूम्रपान से बचना जोखिम कम करने "
            "में मदद कर सकता है।"
        )
    },

    "treatment": {

        "en": (
            "Treatment depends on disease severity. "
            "An ophthalmologist may recommend "
            "monitoring, eye injections, laser "
            "treatment or surgery. This chatbot "
            "cannot prescribe treatment."
        ),

        "kn": (
            "ಚಿಕಿತ್ಸೆಯು ರೋಗದ ತೀವ್ರತೆಯನ್ನು ಅವಲಂಬಿಸಿದೆ. "
            "ನೇತ್ರ ತಜ್ಞರು ಮೇಲ್ವಿಚಾರಣೆ, ಕಣ್ಣಿನ "
            "ಇಂಜೆಕ್ಷನ್, ಲೇಸರ್ ಚಿಕಿತ್ಸೆ ಅಥವಾ "
            "ಶಸ್ತ್ರಚಿಕಿತ್ಸೆಯನ್ನು ಶಿಫಾರಸು ಮಾಡಬಹುದು. "
            "ಈ ಚಾಟ್‌ಬಾಟ್ ಚಿಕಿತ್ಸೆಯನ್ನು ಸೂಚಿಸುವುದಿಲ್ಲ."
        ),

        "hi": (
            "उपचार रोग की गंभीरता पर निर्भर करता "
            "है। नेत्र विशेषज्ञ निगरानी, आँखों के "
            "इंजेक्शन, लेजर उपचार या सर्जरी की "
            "सलाह दे सकते हैं। यह चैटबॉट उपचार "
            "निर्धारित नहीं करता है।"
        )
    },

    "doctor": {

        "en": (
            "Consult a qualified ophthalmologist "
            "for confirmation of your screening "
            "result. Do not delay medical review "
            "because of an AI prediction."
        ),

        "kn": (
            "ತಪಾಸಣೆಯ ಫಲಿತಾಂಶವನ್ನು ದೃಢಪಡಿಸಲು "
            "ಅರ್ಹ ನೇತ್ರ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ. "
            "AI ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ ವೈದ್ಯಕೀಯ "
            "ಪರಿಶೀಲನೆಯನ್ನು ವಿಳಂಬ ಮಾಡಬೇಡಿ."
        ),

        "hi": (
            "स्क्रीनिंग परिणाम की पुष्टि के लिए "
            "योग्य नेत्र विशेषज्ञ से संपर्क करें। "
            "AI परिणाम के कारण चिकित्सकीय "
            "जाँच में देरी न करें।"
        )
    },

    "gradcam": {

        "en": (
            "Grad-CAM is an Explainable AI technique "
            "that highlights image regions associated "
            "with a model prediction. Warmer colours "
            "represent stronger relative positive "
            "activation. The heatmap does not confirm "
            "actual disease lesion locations."
        ),

        "kn": (
            "Grad-CAM ಒಂದು ವಿವರಣಾತ್ಮಕ AI ತಂತ್ರವಾಗಿದೆ. "
            "ಇದು ಮಾದರಿಯ ಮುನ್ಸೂಚನೆಗೆ ಸಂಬಂಧಿಸಿದ "
            "ಚಿತ್ರದ ಪ್ರದೇಶಗಳನ್ನು ತೋರಿಸುತ್ತದೆ. "
            "ಹೀಟ್‌ಮ್ಯಾಪ್ ನಿಜವಾದ ರೋಗದ ಗಾಯಗಳ "
            "ಸ್ಥಳವನ್ನು ದೃಢಪಡಿಸುವುದಿಲ್ಲ."
        ),

        "hi": (
            "Grad-CAM एक व्याख्यात्मक AI तकनीक है "
            "जो मॉडल के पूर्वानुमान से जुड़े छवि "
            "क्षेत्रों को दिखाती है। हीटमैप रोग "
            "के वास्तविक घावों की पुष्टि नहीं करता।"
        )
    },

    "image_quality": {

        "en": (
            "Our system checks image resolution, "
            "brightness, contrast and blur. "
            "If review is required, request qualified "
            "review or upload a clearer retinal image. "
            "Rejected images are not processed. "
            "These quality checks are experimental."
        ),

        "kn": (
            "ನಮ್ಮ ವ್ಯವಸ್ಥೆಯು ಚಿತ್ರದ ರೆಸಲ್ಯೂಶನ್, "
            "ಹೊಳಪು, ಕಾಂಟ್ರಾಸ್ಟ್ ಮತ್ತು ಅಸ್ಪಷ್ಟತೆಯನ್ನು "
            "ಪರಿಶೀಲಿಸುತ್ತದೆ. ಅಗತ್ಯವಿದ್ದರೆ ತಜ್ಞರ "
            "ಪರಿಶೀಲನೆ ಪಡೆಯಿರಿ ಅಥವಾ ಸ್ಪಷ್ಟವಾದ "
            "ರೆಟಿನಾ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ. "
            "ಈ ಪರೀಕ್ಷೆಗಳು ಪ್ರಾಯೋಗಿಕವಾಗಿವೆ."
        ),

        "hi": (
            "हमारा सिस्टम छवि का रिजॉल्यूशन, "
            "चमक, कंट्रास्ट और धुंधलापन जाँचता है। "
            "जरूरत पड़ने पर विशेषज्ञ से समीक्षा "
            "कराएँ या स्पष्ट रेटिना छवि अपलोड करें। "
            "ये गुणवत्ता जाँच प्रयोगात्मक हैं।"
        )
    },

    "prediction": {

        "en": (
            "The AI screening result is a model "
            "prediction, not a confirmed diagnosis. "
            "The model score is not a calibrated "
            "clinical confidence estimate. "
            "A qualified ophthalmologist must "
            "review the result."
        ),

        "kn": (
            "AI ತಪಾಸಣೆಯ ಫಲಿತಾಂಶವು ಮಾದರಿಯ "
            "ಮುನ್ಸೂಚನೆಯಾಗಿದೆ, ದೃಢಪಟ್ಟ ರೋಗನಿರ್ಣಯವಲ್ಲ. "
            "ಮಾದರಿಯ ಅಂಕವು ವೈದ್ಯಕೀಯ ಖಚಿತತೆಯ "
            "ಮಾಪನವಲ್ಲ. ನೇತ್ರ ತಜ್ಞರು ಫಲಿತಾಂಶವನ್ನು "
            "ಪರಿಶೀಲಿಸಬೇಕು."
        ),

        "hi": (
            "AI स्क्रीनिंग परिणाम मॉडल का पूर्वानुमान "
            "है, पुष्टि किया हुआ निदान नहीं। मॉडल "
            "स्कोर चिकित्सकीय निश्चितता का माप "
            "नहीं है। नेत्र विशेषज्ञ से समीक्षा कराएँ।"
        )
    },

    "emergency": {

        "en": (
            "Sudden vision loss or a curtain-like "
            "shadow over your vision may be an eye "
            "emergency. Seek immediate emergency "
            "medical or ophthalmic care. Do not "
            "wait for an AI screening result."
        ),

        "kn": (
            "ಹಠಾತ್ ದೃಷ್ಟಿ ನಷ್ಟ ಅಥವಾ ಕಣ್ಣ ಮುಂದೆ "
            "ಪರದೆಯಂತಹ ನೆರಳು ಕಾಣಿಸುವುದು ತುರ್ತು "
            "ಸ್ಥಿತಿಯಾಗಿರಬಹುದು. ತಕ್ಷಣ ತುರ್ತು "
            "ವೈದ್ಯಕೀಯ ಅಥವಾ ನೇತ್ರ ಚಿಕಿತ್ಸೆಯನ್ನು "
            "ಪಡೆಯಿರಿ. AI ಫಲಿತಾಂಶಕ್ಕಾಗಿ ಕಾಯಬೇಡಿ."
        ),

        "hi": (
            "अचानक दृष्टि हानि या आँखों के सामने "
            "पर्दे जैसी छाया दिखना आपात स्थिति "
            "हो सकती है। तुरंत आपातकालीन चिकित्सा "
            "या नेत्र चिकित्सा सहायता लें। AI "
            "परिणाम की प्रतीक्षा न करें।"
        )
    },

    "unknown": {

        "en": (
            "I could not understand your question. "
            "Please ask about diabetic retinopathy, "
            "symptoms, stages, prevention, treatment, "
            "image quality or Grad-CAM."
        ),

        "kn": (
            "ನಿಮ್ಮ ಪ್ರಶ್ನೆ ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ. "
            "ದಯವಿಟ್ಟು ಡಯಾಬಿಟಿಕ್ ರೆಟಿನೋಪತಿ, "
            "ಲಕ್ಷಣಗಳು, ಹಂತಗಳು, ಚಿಕಿತ್ಸೆ ಅಥವಾ "
            "ಚಿತ್ರದ ಗುಣಮಟ್ಟದ ಬಗ್ಗೆ ಕೇಳಿ."
        ),

        "hi": (
            "मैं आपका प्रश्न समझ नहीं पाया। "
            "कृपया डायबिटिक रेटिनोपैथी, लक्षणों, "
            "चरणों, उपचार या छवि की गुणवत्ता "
            "के बारे में पूछें।"
        )
    }
}


DISCLAIMERS = {

    "en": (
        "This chatbot provides educational "
        "information only. It is not a substitute "
        "for professional medical advice."
    ),

    "kn": (
        "ಈ ಚಾಟ್‌ಬಾಟ್ ಶೈಕ್ಷಣಿಕ ಮಾಹಿತಿಯನ್ನು ಮಾತ್ರ "
        "ನೀಡುತ್ತದೆ. ಇದು ವೈದ್ಯಕೀಯ ಸಲಹೆಗೆ ಪರ್ಯಾಯವಲ್ಲ."
    ),

    "hi": (
        "यह चैटबॉट केवल शैक्षणिक जानकारी "
        "देता है। यह चिकित्सकीय सलाह का "
        "विकल्प नहीं है।"
    )
}


# Identify the user's intent
def detect_intent(question):

    normalized = normalize_text(question)

    intent_scores = {}

    for intent, keywords in INTENTS.items():

        score = 0

        for keyword in keywords:

            keyword = normalize_text(keyword)

            if keyword.isascii():

                pattern = (
                    r"(?<!\w)"
                    + re.escape(keyword)
                    + r"(?!\w)"
                )

                matched = bool(
                    re.search(pattern, normalized)
                )

            else:

                matched = keyword in normalized

            if matched:

                # Emergency always gets priority
                if intent == "emergency":
                    return "emergency"

                score += 1

        if score > 0:

            intent_scores[intent] = score

    # Prioritize specific questions over
    # general disease definitions and greetings
    specific_intents = {

        intent: score

        for intent, score in intent_scores.items()

        if intent not in [
            "definition",
            "greeting"
        ]
    }

    if specific_intents:

        return max(
            specific_intents,
            key=specific_intents.get
        )

    if "definition" in intent_scores:

        return "definition"

    if "greeting" in intent_scores:

        return "greeting"

    return "unknown"


# Main reusable chatbot function
def get_chatbot_response(question, language="auto"):

    if not isinstance(question, str):
        raise ValueError("Question must be text.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if language == "auto":
        language = detect_language(question)

    if language not in SUPPORTED_LANGUAGES:

        raise ValueError(
            "Supported languages: en, kn, hi, auto"
        )

    intent = detect_intent(question)

    response = RESPONSES[intent][language]

    return {

        "status": "success",

        "question": question,

        "language": language,

        "language_name":
            SUPPORTED_LANGUAGES[language],

        "intent": intent,

        "response": response,

        "chatbot_type":
            "Rule-based multilingual NLP",

        "medical_diagnosis": False,

        "disclaimer":
            DISCLAIMERS[language]
    }


# Terminal testing
def main():

    parser = argparse.ArgumentParser(
        description="Multilingual DR Chatbot"
    )

    parser.add_argument(
        "--language",
        default="auto",
        choices=["auto", "en", "kn", "hi"]
    )

    parser.add_argument(
        "--question",
        default=None
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("MULTILINGUAL DR CHATBOT")
    print("=" * 60)

    print("Supported languages:")
    print("English - en")
    print("Kannada - kn")
    print("Hindi   - hi")
    print("Automatic detection - auto")

    if args.question is not None:

        result = get_chatbot_response(
            args.question,
            args.language
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        return

    print("\nType 'exit' to close the chatbot.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in [
            "exit", "quit", "bye"
        ]:

            print("Chatbot: Goodbye!")
            break

        if not question:

            print("Please enter a question.")
            continue

        result = get_chatbot_response(
            question,
            args.language
        )

        print("\nLanguage:", result["language_name"])
        print("Detected Intent:", result["intent"])

        print("\nChatbot:")
        print(result["response"])

        print("\nDisclaimer:")
        print(result["disclaimer"])


if __name__ == "__main__":
    main()