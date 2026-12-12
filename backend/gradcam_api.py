from pathlib import Path
from typing import Literal, Annotated

from fastapi import APIRouter, HTTPException, Path as APIPath
from fastapi.responses import FileResponse


router = APIRouter(tags=["Explainable AI"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_FOLDER = (
    PROJECT_ROOT / "outputs" / "predictions"
)

ImageName = Literal[
    "preprocessed.png",
    "original_heatmap.png",
    "original_overlay.png",
    "masked_heatmap.png",
    "masked_overlay.png",
    "retinal_mask.png"
]


@router.get("/gradcam/{prediction_id}/{image_name}")
def get_gradcam_image(
    prediction_id: Annotated[
        str,
        APIPath(pattern=r"^[a-f0-9]{32}$")
    ],
    image_name: ImageName
):

    prediction_folder = (
        PREDICTIONS_FOLDER / prediction_id
    )

    result_file = (
        prediction_folder / "prediction_result.json"
    )

    image_path = prediction_folder / image_name

    if not result_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Prediction not found."
        )

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Grad-CAM image not found."
        )

    return FileResponse(
        path=image_path,
        media_type="image/png",
        headers={"Cache-Control": "no-store"}
    )