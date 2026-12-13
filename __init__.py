from .range_node import RangeRandomizer
from .tile_size_generator import ClownTileAdvancedRandomSizes
from .segs_tiling_calculator import SEGSTilingCalculator
from .segs_tiling_calculator_advanced import SEGSTilingCalculatorAdvanced
from .make_tile_segs_advanced import MakeTileSEGS_Advanced
from .save_image_text import SaveImageAndText
from .placeholder_replacer import PlaceholderReplacer
from .sigma_scheduled_lora import SigmaScheduledLora
from .curve_to_sigmas import CurveToSigmas
from .list_index_select import PickFromListMulti

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "RandomFloatsFromString": RangeRandomizer,
    "ClownTileAdvancedRandomSizes": ClownTileAdvancedRandomSizes,
    "SEGSTilingCalculator": SEGSTilingCalculator,
    "SEGSTilingCalculatorAdvanced": SEGSTilingCalculatorAdvanced,
    "MakeTileSEGS_Advanced": MakeTileSEGS_Advanced,
    "SaveImageAndText": SaveImageAndText,
    "PlaceholderReplacer": PlaceholderReplacer,
    "SigmaScheduledLora": SigmaScheduledLora,
    "CurveToSigmas": CurveToSigmas,
    "PickFromListMulti": PickFromListMulti,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RandomFloatsFromString": "random floats from string",
    "ClownTileAdvancedRandomSizes": "clown tile advanced random sizes",
    "SEGSTilingCalculator": "SEGS Tiling Calculator",
    "SEGSTilingCalculatorAdvanced": "SEGS Tiling Calculator (Advanced)",
    "MakeTileSEGS_Advanced": "Make Tile SEGS (Advanced)",
    "SaveImageAndText": "Save Image With Text",
    "PlaceholderReplacer": "Placeholder Replacer",
    "SigmaScheduledLora": "Sigma Scheduled LoRA",
    "CurveToSigmas": "Curve to Sigmas",
    "PickFromListMulti": "pick from list (multi)",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
