import json
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_FOLDER = PROJECT_ROOT / "outputs" / "predictions"


def save_blocked_prediction(result):

    if result.get("status") not in ("rejected", "review_required"):
        return result

    result = result.copy()

    prediction_id = uuid.uuid4().hex

    prediction_folder = PREDICTIONS_FOLDER / prediction_id
    prediction_folder.mkdir(parents=True, exist_ok=False)

    result["prediction_id"] = prediction_id
    result["prediction_performed"] = False
    result["predicted_class"] = None
    result["predicted_stage"] = None
    result["model_score_percent"] = None
    result["class_scores_percent"] = {}
    result["explainable_ai"] = None

    result_file = prediction_folder / "prediction_result.json"

    with result_file.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    return result