import numpy as np
import torch

from comfy_api.input import CurveInput

class CurveToSigmas:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "curve": ("CURVE",),  # Output of the core Curve Editor node
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "rescale_min": ("FLOAT", {"default": 0.0, "min": -1000.0, "max": 1000.0, "step": 0.01}),
                "rescale_max": ("FLOAT", {"default": 1.0, "min": -1000.0, "max": 1000.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("SIGMAS",)
    FUNCTION = "generate_sigmas"
    CATEGORY = "own custom nodes"

    def generate_sigmas(self, curve, steps, rescale_min, rescale_max):
        # The CURVE widget on this node sends raw {"points": [...], "interpolation": ...}
        # data; a linked core Curve Editor node sends a CurveInput object. Accept both,
        # same normalization as the core CurveEditor node does. The interpolation mode
        # ("Smooth" = monotone_cubic, "Linear") comes from the curve editor itself.
        try:
            curve_obj = CurveInput.from_raw(curve)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Curve to Sigmas: 'curve' must be curve widget data or a connected Curve Editor output") from exc

        curve_y_values = curve_obj.interp_array(np.linspace(0.0, 1.0, steps))

        # Linear remapping: normalized graph range [0.0, 1.0] -> [rescale_min, rescale_max]
        rescaled_sigmas = rescale_min + curve_y_values * (rescale_max - rescale_min)

        sigmas = torch.tensor(rescaled_sigmas, dtype=torch.float32)
        return (sigmas,)

NODE_CLASS_MAPPINGS = {
    "CurveToSigmas": CurveToSigmas
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CurveToSigmas": "Curve to Sigmas"
}
