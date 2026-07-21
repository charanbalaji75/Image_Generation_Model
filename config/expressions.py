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

# KEY TUNING NOTES:
# - identity_weight (IP-Adapter scale): 0.8-0.9 = face locked, no expression possible
#                                        0.3-0.5 = expression visible, identity still preserved
# - controlnet_weight: 1.0 = rigid keypoint lock (kills expression movement)
#                      0.4-0.7 = allows facial muscle movement for expressions
# - cfg_scale: 7.5-9.0 gives the prompt stronger creative influence over expression

PROMPTS: Dict[str, ExpressionConfig] = {
    "neutral": ExpressionConfig(
        positive_prompt="portrait of the same person with a completely neutral calm facial expression, relaxed eyebrows, closed relaxed mouth, still eyes, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=7.5,
        steps=35,
        controlnet_weight=0.65,
        identity_weight=0.45
    ),
    "happy": ExpressionConfig(
        positive_prompt="portrait of the same person with a big genuine happy smile, wide smile showing teeth, raised cheeks, squinting eyes with crow's feet, joyful expression, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=8.5,
        steps=35,
        controlnet_weight=0.55,
        identity_weight=0.35
    ),
    "sad": ExpressionConfig(
        positive_prompt="portrait of the same person with a deeply sad facial expression, inner brows raised and drawn together, downturned mouth corners, watery eyes, tearful look, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=8.5,
        steps=35,
        controlnet_weight=0.55,
        identity_weight=0.35
    ),
    "angry": ExpressionConfig(
        positive_prompt="portrait of the same person with an intense angry expression, deeply furrowed brows pulled together, narrowed fierce eyes, tight clenched jaw, flared nostrils, tense face, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=9.0,
        steps=35,
        controlnet_weight=0.55,
        identity_weight=0.35
    ),
    "fear": ExpressionConfig(
        positive_prompt="portrait of the same person with an intense fearful scared expression, eyebrows raised and pulled together, eyes wide open in fear, mouth slightly open trembling, pale shocked face, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=9.0,
        steps=35,
        controlnet_weight=0.55,
        identity_weight=0.30
    ),
    "disgust": ExpressionConfig(
        positive_prompt="portrait of the same person with a strong disgusted repulsed expression, nose wrinkled, upper lip raised and curled, eyes narrowed, brows furrowed and lowered, aversion expression, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=9.0,
        steps=35,
        controlnet_weight=0.55,
        identity_weight=0.35
    ),
    "surprise": ExpressionConfig(
        positive_prompt="portrait of the same person with a genuine shocked surprised expression, eyebrows raised high, eyes wide open, mouth open in surprise, jaw dropped, astonished look, studio lighting, photorealistic, 8k, highly detailed face",
        negative_prompt=NEGATIVE_PROMPT,
        cfg_scale=9.0,
        steps=35,
        controlnet_weight=0.50,
        identity_weight=0.30
    ),
}
