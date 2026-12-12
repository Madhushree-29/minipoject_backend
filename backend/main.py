import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException

from ai.predict_final import analyze_retinal_image
from backend.response_formatter import format_prediction_response
from backend.prediction_storage import save_blocked_prediction
from backend.chatbot_api import router as chatbot_router


app = FastAPI(
    title="Explainable AI for Diabetic Retinopathy",
    description="Backend API for DR screening, XAI, chatbot and reports",
    version="1.0.0"
)

app.include_router(chatbot_router)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024


@app.get("/")
def home():
    return {
        "status": "success",
        "message": "DR Explainable AI Backend is running",
        "version": "1.0.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "backend": "FastAPI",
        "clinical_validation": False
    }


@app.post("/predict")
def predict_retinal_image(file: UploadFile = File(...)):

    try:
        filename = Path(file.filename or "image").name
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Only PNG, JPG, JPEG and BMP images are supported."
            )

        content = file.file.read(MAX_FILE_SIZE + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 10 MB."
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            image_path = Path(temp_dir) / filename
            image_path.write_bytes(content)

            result = analyze_retinal_image(str(image_path))
            result = save_blocked_prediction(result)
            return format_prediction_response(result)

    except HTTPException:
        raise

    except Exception:
        logger.exception("Retinal image prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the retinal image."
        )

    finally:
        file.file.close()

from backend.report_api import router as report_router
app.include_router(report_router)

from backend.gradcam_api import router as gradcam_router
app.include_router(gradcam_router)

from backend.download_api import router as download_router
app.include_router(download_router)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"]
)
