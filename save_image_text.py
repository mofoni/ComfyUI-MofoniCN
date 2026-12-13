import os
import re
import numpy as np
import torch
from PIL import Image

class SaveImageAndText:
    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", ),
                "text": ("STRING", {"multiline": True, "default": ""}),
                "image_path": ("STRING", {"default": "./output/images/"}),
                "text_path": ("STRING", {"default": "./output/texts/"}),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "format": (["png", "jpg"],),
                "save_mode": (["increment", "overwrite"],),
            },
            "optional": {
                "jpg_quality": ("INT", {"default": 95, "min": 1, "max": 100, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "saved_paths")
    FUNCTION = "save_files"
    OUTPUT_NODE = True
    CATEGORY = "own custom nodes"

    def save_files(self, images, text, image_path, text_path, filename_prefix, format, save_mode, jpg_quality=95):
        resolved_image_path = os.path.abspath(os.path.expanduser(image_path))
        resolved_text_path = os.path.abspath(os.path.expanduser(text_path))

        # Split filename_prefix to extract any subdirectory levels provided in the filename field
        sub_dir = os.path.dirname(filename_prefix)
        base_prefix = os.path.basename(filename_prefix)

        # Fallback if filename_prefix is empty (e.g. user passed just "test/")
        if not base_prefix:
            base_prefix = "ComfyUI"

        # Target paths resolve to the subdirectories if provided
        target_image_dir = os.path.abspath(os.path.join(resolved_image_path, sub_dir))
        target_text_dir = os.path.abspath(os.path.join(resolved_text_path, sub_dir))

        if not os.path.exists(target_image_dir):
            os.makedirs(target_image_dir, exist_ok=True)
        if not os.path.exists(target_text_dir):
            os.makedirs(target_text_dir, exist_ok=True)

        saved_paths_list = []

        if save_mode == "increment":
            pattern = re.compile(rf"^{re.escape(base_prefix)}_(\d{{4}})\.(?:png|jpg|jpeg|txt)$", re.IGNORECASE)
            existing_indices = []

            # Check both target subdirectories to ensure we don't overwrite files
            for target_dir in [target_image_dir, target_text_dir]:
                try:
                    if os.path.exists(target_dir):
                        for f in os.listdir(target_dir):
                            match = pattern.match(f)
                            if match:
                                existing_indices.append(int(match.group(1)))
                except OSError:
                    pass

            counter = max(existing_indices) + 1 if existing_indices else 1
        else:
            counter = None

        for i, img in enumerate(images):
            img_np = 255. * img.cpu().numpy()
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)

            if save_mode == "increment":
                filename = f"{base_prefix}_{counter:04d}"
                counter += 1
            else:
                if len(images) > 1:
                    filename = f"{base_prefix}_{i}"
                else:
                    filename = base_prefix

            img_ext = "." + format.lower()
            img_filename = filename + img_ext
            txt_filename = filename + ".txt"

            img_filepath = os.path.join(target_image_dir, img_filename)
            txt_filepath = os.path.join(target_text_dir, txt_filename)

            if format.lower() == "png":
                pil_img.save(img_filepath, format="PNG")
            else:
                if pil_img.mode in ("RGBA", "LA"):
                    pil_img = pil_img.convert("RGB")
                pil_img.save(img_filepath, format="JPEG", quality=jpg_quality)

            with open(txt_filepath, "w", encoding="utf-8") as f:
                f.write(text)

            saved_paths_list.append(img_filepath)

        saved_paths_str = ", ".join(saved_paths_list)
        return (images, saved_paths_str)
