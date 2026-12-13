import torch
import numpy as np
import math
import logging


class MakeTileSEGS_Advanced:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                     "images": ("IMAGE", ),
                     "tile_width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                     "tile_height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                     "crop_factor": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10, "step": 0.01}),
                     "min_overlap": ("INT", {"default": 5, "min": 0, "max": 512, "step": 1}),
                     "filter_segs_dilation": ("INT", {"default": 20, "min": -255, "max": 255, "step": 1}),
                     "mask_irregularity": ("FLOAT", {"default": 0, "min": 0, "max": 1.0, "step": 0.01}),
                     "irregular_mask_mode": (["Reuse fast", "Reuse quality", "All random fast", "All random quality"],)
                    },
                "optional": {
                    "filter_in_segs_opt": ("SEGS", ),
                    "filter_out_segs_opt": ("SEGS", ),
                    }
                }

    RETURN_TYPES = ("SEGS",)
    FUNCTION = "doit"
    CATEGORY = "ImpactPack/Util"

    @staticmethod
    def doit(images, tile_width, tile_height, crop_factor, min_overlap, filter_segs_dilation, mask_irregularity=0, irregular_mask_mode="Reuse fast", filter_in_segs_opt=None, filter_out_segs_opt=None):
        # The Impact Pack adds its modules/ directory to sys.path only while it is
        # being imported, and ComfyUI loads custom nodes in no guaranteed order.
        # Importing here instead of at module scope keeps this node working
        # regardless of which pack loads first.
        try:
            import impact.core as core
            import impact.utils as utils
        except ImportError as exc:
            raise ImportError("Make Tile SEGS (Advanced) requires the ComfyUI-Impact-Pack (https://github.com/ltdrdata/ComfyUI-Impact-Pack)") from exc

        min_dim = min(tile_width, tile_height)
        if min_dim <= 2*min_overlap:
            new_min_overlap = int(min_dim / 2)
            logging.info(f"[MakeTileSEGS_Advanced] min_overlap adjusted from {min_overlap} to {new_min_overlap}")
            min_overlap = new_min_overlap

        _, ih, iw, _ = images.shape

        mask_cache = None
        mask_quality = 512
        if mask_irregularity > 0:
            if irregular_mask_mode == "Reuse fast":
                mask_quality = 128
                mask_cache = np.zeros((128, 128)).astype(np.float32)
                core.random_mask(mask_cache, (0, 0, 128, 128), factor=mask_irregularity, size=mask_quality)
            elif irregular_mask_mode == "Reuse quality":
                mask_quality = 512
                mask_cache = np.zeros((512, 512)).astype(np.float32)
                core.random_mask(mask_cache, (0, 0, 512, 512), factor=mask_irregularity, size=mask_quality)
            elif irregular_mask_mode == "All random fast":
                mask_quality = 512

        if mask_irregularity > 0:
            compensate = max(6, int(mask_quality * mask_irregularity / 4))
            min_overlap += compensate
            tile_width += compensate*2
            tile_height += compensate*2

        if filter_out_segs_opt is not None:
            exclusion_mask = core.segs_to_combined_mask(filter_out_segs_opt)
            exclusion_mask = utils.make_3d_mask(exclusion_mask)
            exclusion_mask = utils.resize_mask(exclusion_mask, (ih, iw))
            exclusion_mask = utils.dilate_mask(exclusion_mask.cpu().numpy(), filter_segs_dilation)
        else:
            exclusion_mask = None

        if filter_in_segs_opt is not None:
            and_mask = core.segs_to_combined_mask(filter_in_segs_opt)
            and_mask = utils.make_3d_mask(and_mask)
            and_mask = utils.resize_mask(and_mask, (ih, iw))
            and_mask = utils.dilate_mask(and_mask.cpu().numpy(), filter_segs_dilation)

            a, b = core.mask_to_segs(and_mask, True, 1.0, False, 0)
            if len(b) == 0:
                return ((a, b),)

            start_x, start_y, c, d = b[0].crop_region
            w = c - start_x
            h = d - start_y
        else:
            start_x = 0
            start_y = 0
            h, w = ih, iw
            and_mask = None

        tile_width = min(tile_width, w)
        tile_height = min(tile_height, h)

        # Added -0.001 epsilon to math.ceil to prevent float precision errors causing extra tiles
        n_horizontal = math.ceil((w - min_overlap) / (tile_width - min_overlap) - 0.001) if tile_width > min_overlap else 1
        n_vertical = math.ceil((h - min_overlap) / (tile_height - min_overlap) - 0.001) if tile_height > min_overlap else 1

        w_overlap_sum = (tile_width * n_horizontal) - w
        if w_overlap_sum < 0:
            n_horizontal += 1
            w_overlap_sum = (tile_width * n_horizontal) - w
        w_overlap_size = 0 if n_horizontal <= 1 else int(w_overlap_sum/(n_horizontal-1))

        h_overlap_sum = (tile_height * n_vertical) - h
        if h_overlap_sum < 0:
            n_vertical += 1
            h_overlap_sum = (tile_height * n_vertical) - h
        h_overlap_size = 0 if n_vertical <= 1 else int(h_overlap_sum/(n_vertical-1))

        new_segs = []
        y = start_y
        for j in range(0, n_vertical):
            x = start_x
            for i in range(0, n_horizontal):
                x1, y1 = x, y
                x2 = min(x + tile_width, iw)
                # Ensure x1 is pushed back if we hit the right edge to maintain tile_width
                if x2 == iw: x1 = max(0, iw - tile_width)

                y2 = min(y + tile_height, ih)
                # Ensure y1 is pushed back if we hit the bottom edge to maintain tile_height
                if y2 == ih: y1 = max(0, ih - tile_height)

                bbox = x1, y1, x2, y2
                crop_region = utils.make_crop_region(iw, ih, bbox, crop_factor)
                cx1, cy1, cx2, cy2 = crop_region

                mask = np.zeros((cy2 - cy1, cx2 - cx1)).astype(np.float32)
                rel_left, rel_top = x1 - cx1, y1 - cy1
                rel_right, rel_bot = x2 - cx1, y2 - cy1

                if mask_irregularity > 0:
                    if mask_cache is not None:
                        core.adaptive_mask_paste(mask, mask_cache, (rel_left, rel_top, rel_right, rel_bot))
                    else:
                        core.random_mask(mask, (rel_left, rel_top, rel_right, rel_bot), factor=mask_irregularity, size=mask_quality)

                    # Corner filling
                    if rel_left == 0: mask[rel_top:rel_bot, :int((x2-x1)/8)] = 1.0
                    if rel_top == 0: mask[:int((y2-y1)/8), rel_left:rel_right] = 1.0
                    if rel_right == mask.shape[1]: mask[rel_top:rel_bot, -int((x2-x1)/8):] = 1.0
                    if rel_bot == mask.shape[0]: mask[-int((y2-y1)/8):, rel_left:rel_right] = 1.0
                else:
                    mask[rel_top:rel_bot, rel_left:rel_right] = 1.0

                mask_tensor = torch.tensor(mask)
                if exclusion_mask is not None:
                    mask_tensor[exclusion_mask[cy1:cy2, cx1:cx2] != 0] = 0.0
                if and_mask is not None:
                    mask_tensor[and_mask[cy1:cy2, cx1:cx2] == 0] = 0.0

                if not torch.all(mask_tensor == 0.0):
                    item = core.SEG(None, mask_tensor.numpy(), 1.0, crop_region, bbox, "", None)
                    new_segs.append(item)

                x += tile_width - w_overlap_size
            y += tile_height - h_overlap_size

        return (( (ih, iw), new_segs ),)

NODE_CLASS_MAPPINGS = {"MakeTileSEGS_Advanced": MakeTileSEGS_Advanced}
NODE_DISPLAY_NAME_MAPPINGS = {"MakeTileSEGS_Advanced": "Make Tile SEGS (Advanced)"}
