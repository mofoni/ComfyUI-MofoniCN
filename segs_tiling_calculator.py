import torch

class SEGSTilingCalculator:
    """
    Calculates optimal tile sizes for SEGS upscaling.
    Ensures tiles are distributed evenly (minimizing tile count) while
    reaching a target sampling resolution after scaling.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_sampling_res": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 16}),
                "crop_factor": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 10.0, "step": 0.1}),
                "upscale_factor": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("bbox_size", "guide_size", "tiles_x", "tiles_y", "debug_info")
    FUNCTION = "calculate"
    CATEGORY = "Image/Tiling"

    def calculate(self, image, target_sampling_res, crop_factor, upscale_factor):
        # Tensor shape is [Batch, Height, Width, Channels]
        _, height, width, _ = image.shape

        # Calculate the base bbox size needed to hit target_sampling_res
        # target / (crop * scale)
        target_base_size = target_sampling_res / (crop_factor * upscale_factor)

        # CHANGED: Use round() instead of floor() to get "as close as possible"
        # to the target resolution. This prevents 1.9 tiles from becoming 1 giant tile.
        tiles_x = max(1, int(round(width / target_base_size)))
        tiles_y = max(1, int(round(height / target_base_size)))

        # Calculate actual size needed to cover image with this grid
        opt_width = width / tiles_x
        opt_height = height / tiles_y

        # Use the larger dimension to ensure full coverage (square-ish tiles)
        ideal_bbox = max(opt_width, opt_height)

        # Align bbox_size (for Make Tile SEGS) to 16 pixel steps
        bbox_size = int(round(ideal_bbox / 16) * 16)

        # Calculate guide_size (for Sampler) and align to 16 pixel steps
        raw_guide = bbox_size * crop_factor * upscale_factor
        guide_size = int(round(raw_guide / 16) * 16)

        debug_info = (
            f"Mode: Close-as-Possible | "
            f"Grid: {tiles_x}x{tiles_y} ({tiles_x * tiles_y} total) | "
            f"BBox: {bbox_size}px | "
            f"Guide: {guide_size}px (Target: {target_sampling_res})"
        )

        return (bbox_size, guide_size, tiles_x, tiles_y, debug_info)

NODE_CLASS_MAPPINGS = {"SEGSTilingCalculator": SEGSTilingCalculator}
NODE_DISPLAY_NAME_MAPPINGS = {"SEGSTilingCalculator": "SEGS Tiling Calculator"}
