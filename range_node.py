import re
import random

class RangeRandomizer:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "example +1.00#+2.50"}),
                "delimiter": ("STRING", {"default": "#"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            }
        }

    # INPUT_IS_LIST = True tells ComfyUI to pass inputs as Python lists []
    INPUT_IS_LIST = True

    # OUTPUT_IS_LIST = (True,) tells ComfyUI that the returned tuple contains a list
    OUTPUT_IS_LIST = (True,)

    RETURN_TYPES = ("STRING",)
    FUNCTION = "process_text"
    CATEGORY = "own custom nodes"

    def process_text(self, text, delimiter, seed):
        # Ensure everything is a list, handling ComfyUI's list structures safely
        texts = text if isinstance(text, list) else [text]
        seeds = seed if isinstance(seed, list) else [seed]
        delim_input = delimiter[0] if isinstance(delimiter, list) else delimiter

        delim_esc = re.escape(delim_input)
        pattern = rf"([+-]?\d*\.?\d+){delim_esc}([+-]?\d*\.?\d+)"

        results_list = []

        # Determine how many items to process based on the max length of inputs
        max_len = max(len(texts), len(seeds))

        # Loop through using indices to safely handle mismatched list lengths
        for i in range(max_len):
            # If one list is shorter, cycle back to the first element (or use standard modulo)
            current_text = texts[i % len(texts)]
            current_seed = seeds[i % len(seeds)]

            gen = random.Random(current_seed)

            def match_handler(match):
                s1, s2 = match.group(1), match.group(2)

                def get_precision(s):
                    if "." in s:
                        return len(s.split(".")[1])
                    return 0

                precision = max(get_precision(s1), get_precision(s2))

                try:
                    val1, val2 = float(s1), float(s2)
                    low, high = min(val1, val2), max(val1, val2)
                    res = gen.uniform(low, high)
                    return f"{res:.{precision}f}"
                except ValueError:
                    return match.group(0)

            # Process the specific text item with its specific seed
            processed_text = re.sub(pattern, match_handler, current_text)
            results_list.append(processed_text)

        # Return a tuple containing the list of unique strings
        return (results_list,)

# Node registration mapping
NODE_CLASS_MAPPINGS = {
    "RangeRandomizer": RangeRandomizer
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RangeRandomizer": "Range Randomizer (Seeded)"
}
