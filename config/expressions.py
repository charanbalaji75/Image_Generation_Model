from pydantic import BaseModel
from typing import Dict

class ExpressionConfig(BaseModel):
    positive_prompt: str
    negative_prompt: str
    cfg_scale: float
    steps: int
    controlnet_weight: float
    identity_weight: float

# Negative prompt discouraging identity/quality issues
NEGATIVE_PROMPT = (
    "different person, identity change, deformed face, distorted facial structure, extra eyes, "
    "extra mouth, duplicate teeth, bad anatomy, plastic skin, excessive smoothing, blurry face, "
    "asymmetric artifacts, cartoon appearance, changed hairstyle, changed background, painting, "
    "drawing, illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured"
)

PROMPTS: Dict[str, ExpressionConfig] = {
    "neutral": ExpressionConfig(
        positive_prompt="the same person with a neutral relaxed facial expression, relaxed eyebrows, relaxed eyes and mouth, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.9
    ),
    "happy": ExpressionConfig(
        positive_prompt="the same person with a natural genuine happy facial expression, realistic smile, raised cheeks, naturally engaged eyes, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.85
    ),
    "sad": ExpressionConfig(
        positive_prompt="the same person with a realistic sad facial expression, subtly raised inner eyebrows, slightly lowered mouth corners, natural emotional appearance, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.85
    ),
    "angry": ExpressionConfig(
        positive_prompt="the same person with a realistic angry facial expression, lowered and contracted eyebrows, focused tense eyes, subtle tension around the mouth, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.8
    ),
    "fear": ExpressionConfig(
        positive_prompt="the same person with a realistic fearful facial expression, raised eyebrows, widened eyes, naturally tense and slightly open mouth, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.75
    ),
    "disgust": ExpressionConfig(
        positive_prompt="the same person with a realistic disgusted facial expression, slightly wrinkled nose, raised upper lip, natural asymmetric facial tension, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.8
    ),
    "surprise": ExpressionConfig(
        positive_prompt="the same person with a realistic surprised facial expression, raised eyebrows, widened eyes, naturally open mouth, photorealistic, high quality, highly detailed",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.0,
        steps=30,
        controlnet_weight=1.0,
        identity_weight=0.75
    )
}
