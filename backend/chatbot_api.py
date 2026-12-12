from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai.chatbot import get_chatbot_response


router = APIRouter(tags=["Chatbot"])


class ChatbotRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    language: Literal["auto", "en", "kn", "hi"] = "auto"


@router.post("/chatbot")
def chatbot(request: ChatbotRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        return get_chatbot_response(
            question=question,
            language=request.language
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
