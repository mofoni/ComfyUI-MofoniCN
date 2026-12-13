import torch
import math

class SEGSTilingCalculatorAdvanced:
    """
    Calculates independent optimal tile width and height for SEGS upscaling.
    Syncs perfectly with Make Tile SEGS (Advanced) by accounting for min_overlap.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_sampling_res": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 16}),
                "crop_factor": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 10.0, "step": 0.1}),
                "upscale_factor": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05}),
                "min_overlap": ("INT", {"default": 15, "min": 0, "max": 512, "step": 1}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("tile_width", "tile_height", "tiles_x", "tiles_y", "crop_factor", "min_overlap", "debug_info")
    FUNCTION = "calculate"
    CATEGORY = "Image/Tiling"

    def calculate(self, image, target_sampling_res, crop_factor, upscale_factor, min_overlap):
        _, height, width, _ = image.shape

        # The resolution we want the sampler to 'see' before it gets upscaled/cropped
        target_base_size = target_sampling_res / (crop_factor * upscale_factor)

        # Proper tiling formula: N = (Width - Overlap) / (TileSize - Overlap)
        tiles_x = max(1, int(round((width - min_overlap) / (target_base_size - min_overlap)))) if target_base_size > min_overlap else 1
        tiles_y = max(1, int(round((height - min_overlap) / (target_base_size - min_overlap)))) if target_base_size > min_overlap else 1

        # Now we solve for the actual Tile Width (S) needed for that N: S = (W + (N-1)O) / N
        if tiles_x > 1:
            tile_width = (width + (tiles_x - 1) * min_overlap) / tiles_x
        else:
            tile_width = width

        if tiles_y > 1:
            tile_height = (height + (tiles_y - 1) * min_overlap) / tiles_y
        else:
            tile_height = height

        tile_width = int(math.ceil(tile_width / 16) * 16)
        tile_height = int(math.ceil(tile_height / 16) * 16)

        debug_info = (
            f"Grid: {tiles_x}x{tiles_y} | "
            f"Tile: {tile_width}x{tile_height} | "
            f"Target: {target_sampling_res}px"
        )

        return (tile_width, tile_height, tiles_x, tiles_y, crop_factor, min_overlap, debug_info)

NODE_CLASS_MAPPINGS = {"SEGSTilingCalculatorAdvanced": SEGSTilingCalculatorAdvanced}
NODE_DISPLAY_NAME_MAPPINGS = {"SEGSTilingCalculatorAdvanced": "SEGS Tiling Calculator (Advanced)"}
