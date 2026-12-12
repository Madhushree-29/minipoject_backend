import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from ai.report_generator import generate_report
from backend.response_formatter import format_report_response


router = APIRouter(tags=["Reports"])

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_FOLDER = PROJECT_ROOT / "outputs" / "predictions"


class ReportRequest(BaseModel):
    prediction_id: str = Field(
        pattern=r"^[a-f0-9]{32}$"
    )
    language: Literal["en", "kn", "hi"] = "en"


@router.post("/report")
def create_report(request: ReportRequest):

    result_file = (
        PREDICTIONS_FOLDER
        / request.prediction_id
        / "prediction_result.json"
    )

    if not result_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Prediction result not found."
        )

    try:
        with result_file.open("r", encoding="utf-8") as file:
            ai_result = json.load(file)

        if ai_result.get("prediction_id") != request.prediction_id:
            raise HTTPException(
                status_code=409,
                detail="Prediction ID mismatch."
            )

        report = generate_report(
            ai_result=ai_result,
            doctor_notes="",
            language=request.language
        )

        return format_report_response(report)

    except HTTPException:
        raise

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid prediction result."
        )

    except Exception:
        logger.exception("Report generation failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate screening report."
        )
