from pydantic import BaseModel
from typing import Dict

class ExpressionConfig(BaseModel):
    positive_prompt: str
    negative_prompt: str
    cfg_scale: float
    steps: int
    controlnet_weight: float
    identity_weight: float

# Prompts tailored specifically to modify expressions while prompting the generator to respect features
PROMPTS: Dict[str, ExpressionConfig] = {
    "happy": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person smiling happily, joyful eyes, "
            "warm smile showing teeth, detailed facial muscles, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "sad, angry, fear, closed eyes, low quality, bad anatomy, deformed face, blur, "
            "noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.9
    ),
    "sad": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person looking sad, sorrowful eyes, "
            "downward mouth corners, detailed facial muscles, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "happy, smile, angry, surprise, open eyes, low quality, bad anatomy, deformed face, "
            "blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.9
    ),
    "angry": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person looking angry, furrowed eyebrows, "
            "intense gaze, tightened lips, frowning facial muscles, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "happy, smile, sad, fear, surprise, laughing, low quality, bad anatomy, deformed face, "
            "blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.8
    ),
    "fear": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person looking terrified, wide fearful eyes, "
            "gasping mouth, tense facial muscles, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "happy, smile, calm, neutral, sleeping, low quality, bad anatomy, deformed face, "
            "blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.75
    ),
    "surprise": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person looking surprised, wide eyes, "
            "raised eyebrows, open mouth, shocked facial expression, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "sad, angry, calm, neutral, closed eyes, low quality, bad anatomy, deformed face, "
            "blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.75
    ),
    "disgust": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person with a disgusted expression, wrinkled nose, "
            "raised upper lip, squinched eyes, detailed facial muscles, natural skin, photorealistic, "
            "soft lighting, highly detailed face, preserve background"
        ),
        negative_prompt=(
            "happy, smile, neutral, surprise, open eyes, low quality, bad anatomy, deformed face, "
            "blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.8
    ),
    "neutral": ExpressionConfig(
        positive_prompt=(
            "A realistic studio portrait of the same person with a neutral expression, calm face, "
            "relaxed facial muscles, natural skin, photorealistic, soft lighting, highly detailed face, "
            "preserve background"
        ),
        negative_prompt=(
            "smiling, crying, angry, fearful, shocked, closed eyes, low quality, bad anatomy, "
            "deformed face, blur, noise, different person, caricature, painting, cartoon"
        ),
        cfg_scale=7.5,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.9
    )
}
