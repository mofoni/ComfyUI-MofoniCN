import random
import math

class ClownTileAdvancedRandomSizes:
    """
    A custom ComfyUI node to generate a comma-separated list of tile dimensions
    for Tiled KSamplers. This version optimizes tile sizes based on an input
    image resolution to minimize the total tile count while maintaining
    ~X megapixel resolution per tile.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "image_width": ("INT", {"default": 2048, "min": 64, "max": 16384, "step": 16}),
                "image_height": ("INT", {"default": 2048, "min": 64, "max": 16384, "step": 16}),
                "target_megapixels": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "min_side_length": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 16}),
                "max_side_length": ("INT", {"default": 3136, "min": 64, "max": 8192, "step": 16}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate_list"
    CATEGORY = "own custom nodes"

    def generate_list(self, steps, image_width, image_height, target_megapixels, min_side_length, max_side_length, overlap, seed):
        random.seed(seed)

        target_area = int(target_megapixels * 1000000)
        tile_dimensions = []

        for _ in range(steps):
            # To minimize the number of tiles, we should aim for tiles that
            # are factors of the image dimensions or fit cleanly with the overlap.

            # 1. Determine a set of "efficient" aspect ratios.
            # Instead of purely random, we pick a random width and then adjust it
            # slightly to be an efficient divisor of (image_size - overlap).

            # Calculate potential width based on target area and min/max
            w_min_bound = max(min_side_length, target_area // max_side_length)
            w_max_bound = min(max_side_length, target_area // min_side_length)

            if w_min_bound >= w_max_bound:
                w_base = int(target_area**0.5)
            else:
                w_base = random.randint(w_min_bound, w_max_bound)

            # Logic to minimize tile count:
            # We want: (image_width - overlap) / (tile_width - overlap) to be an integer.
            # So we try to find a width near w_base that satisfies this.

            def get_optimized_side(image_dim, target_side, overlap_val, min_val, max_val):
                best_side = target_side
                min_tiles = float('inf')

                # Check a range around our target_side to find a value that reduces tile count
                for test_side in range(max(min_val, target_side - 128), min(max_val, target_side + 128) + 1, 16):
                    if test_side <= overlap_val: continue

                    # Number of tiles needed for this dimension:
                    # tiles = ceil((image - overlap) / (side - overlap))
                    num_tiles = math.ceil((image_dim - overlap_val) / (test_side - overlap_val))

                    # We prefer fewer tiles, then closer to target area
                    if num_tiles < min_tiles:
                        min_tiles = num_tiles
                        best_side = test_side
                return best_side

            # Optimize width and then calculate height to stay near MP target
            opt_width = get_optimized_side(image_width, w_base, overlap, min_side_length, max_side_length)

            # Recalculate target height to keep Megapixels consistent
            h_base = target_area // opt_width
            opt_height = get_optimized_side(image_height, h_base, overlap, min_side_length, max_side_length)

            # Final 16-pixel alignment and clamping
            width = (opt_width // 16) * 16
            height = (opt_height // 16) * 16

            width = max(min(width, max_side_length), min_side_length)
            height = max(min(height, max_side_length), min_side_length)

            tile_dimensions.append(str(width))
            tile_dimensions.append(str(height))

        result_string = ",".join(tile_dimensions)
        return (result_string,)

NODE_CLASS_MAPPINGS = {
    "ClownTileAdvancedRandomSizes": ClownTileAdvancedRandomSizes
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ClownTileAdvancedRandomSizes": "clown tile advanced random sizes"
}
