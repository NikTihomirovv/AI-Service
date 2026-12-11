from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile

from api.dependencies import get_image_animation_service, get_temporary_image_store
from api.schemas.animation import GenerateAudioField, ImageAnimationResponse, VideoOutputField
from service.ai_clients.ai_client_protocols import VideoOutput
from service.image_animation_service import ImageAnimationService
from service.temporary_images import ASSET_PATH, ImageTooLarge, InvalidImage, TemporaryImageStore


router = APIRouter(tags=["Animation"])


@router.post("/api/v1/images/animate", response_model=ImageAnimationResponse)
async def animate_image(
    file: Annotated[UploadFile, File()],
    prompt: Annotated[str, Form(min_length=1, max_length=8000)],
    width: VideoOutputField,
    height: VideoOutputField,
    duration: VideoOutputField,
    service: Annotated[ImageAnimationService, Depends(get_image_animation_service)],
    generate_audio: GenerateAudioField = False,
) -> ImageAnimationResponse:
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(422, "Prompt cannot be blank")
    try:
        output = VideoOutput(width, height, duration, generate_audio=generate_audio)
        return ImageAnimationResponse(video_base64=await service.animate(file.file, prompt, output))
    except ImageTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get(f"{ASSET_PATH}/{{token}}")
def temporary_image(
    token: str,
    store: Annotated[TemporaryImageStore, Depends(get_temporary_image_store)],
) -> Response:
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    asset = store.read(token)
    if asset is None:
        raise HTTPException(404, "Temporary image not found", headers=headers)
    content, media_type = asset
    return Response(content, media_type=media_type, headers=headers)
