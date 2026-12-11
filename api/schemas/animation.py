from typing import Annotated

from fastapi import Form
from pydantic import BaseModel, PositiveInt


VideoOutputField = Annotated[PositiveInt, Form()]
GenerateAudioField = Annotated[bool, Form(description="Generate synchronized audio")]


class ImageAnimationResponse(BaseModel):
    video_base64: str
