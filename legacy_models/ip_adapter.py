"""
Thin wrapper around IP-Adapter FaceID configuration. The actual weights are
loaded onto the SDXL pipeline in models/stable_diffusion.py (diffusers'
`load_ip_adapter` handles attention-layer injection); this module owns the
identity-strength policy so it's tunable independent of the pipeline plumbing.
"""
from utils.config import IDENTITY_STRENGTH


class IPAdapterFaceID:
    def __init__(self, base_scale: float = IDENTITY_STRENGTH):
        self.base_scale = base_scale

    def scale_for_expression(self, expression: str) -> float:
        """
        Expressions that distort the face more (fear, surprise, disgust) get a
        very slightly lower identity scale so the expression isn't fighting the
        identity lock; subtle expressions (neutral, sad) keep full strength.
        """
        distortion_heavy = {"fear", "surprise", "disgust", "angry"}
        if expression in distortion_heavy:
            return max(0.7, self.base_scale - 0.1)
        return self.base_scale
