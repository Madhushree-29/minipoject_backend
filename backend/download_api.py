from pathlib import Path
from typing import Literal, Annotated

from fastapi import APIRouter, HTTPException, Path as APIPath
from fastapi.responses import FileResponse


router = APIRouter(tags=["Report Downloads"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_FOLDER = PROJECT_ROOT / "outputs" / "reports"


@router.get("/reports/{report_id}/download")
def download_report(
    report_id: Annotated[
        str,
        APIPath(pattern=r"^[a-f0-9]{32}$")
    ],
    language: Literal["en", "kn", "hi"] = "en",
    file_format: Literal["txt", "json"] = "txt"
):

    filename = f"screening_report_{language}.{file_format}"

    report_path = REPORTS_FOLDER / report_id / filename

    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Report file not found."
        )

    media_type = (
        "text/plain"
        if file_format == "txt"
        else "application/json"
    )

    return FileResponse(
        path=report_path,
        media_type=media_type,
        filename=filename,
        headers={"Cache-Control": "no-store"}
    )