# ComfyUI-MofoniCN

A small collection of custom nodes for [ComfyUI](https://github.com/comfyanonymous/ComfyUI):
prompt helpers, seeded randomizers, SEGS tiling utilities and a sigma-scheduled LoRA loader.

> **Disclaimer**
>
> This pack was vibe-coded with an AI assistant. It has not been systematically
> reviewed, audited or tested for edge cases. Read the code before you rely on
> it, and use it at your own risk.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/mofoni/ComfyUI-MofoniCN.git
```

Restart ComfyUI. All nodes appear under their respective categories in the node menu.

There are no pip dependencies — the pack only uses what ComfyUI already ships with
(`torch`, `numpy`, `Pillow`) plus the ComfyUI core API.

### Optional: ComfyUI-Impact-Pack

`Make Tile SEGS (Advanced)` builds on the Impact Pack. The node is always registered,
but running it without [ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)
installed fails with a clear error message. Every other node in this pack is unaffected.

## Nodes

### Prompt & text

| Node | Description |
|---|---|
| **Placeholder Replacer** | Resolves nested `<<key:value>>` definitions and `<<key>>` references in a prompt string. Definitions are parsed inside-out, so placeholders can reference other placeholders. Returns the resolved text plus the cleaned definition string. |
| **random floats from string** | Replaces numeric ranges such as `+1.00#+2.50` with seeded random values, keeping the decimal precision of the input. The delimiter is configurable. |
| **Save Image With Text** | Saves images and a matching `.txt` sidecar into separate directories. Supports `increment` (never overwrites) and `overwrite` modes, PNG/JPEG and a JPEG quality setting. |

### Sampling & LoRA

| Node | Description |
|---|---|
| **Curve to Sigmas** | Converts a Curve Editor curve into a `SIGMAS` tensor. The normalized curve range `0.0–1.0` is linearly remapped to `rescale_min`–`rescale_max`. |

### Experimental

| Node | Description |
|---|---|
| **Sigma Scheduled LoRA** | Applies a LoRA whose strength follows a per-step schedule from a `SIGMAS` input instead of a fixed value. Sigma values are normalized against the largest one, so `strength_model` stays the upper bound and the schedule works the same on SD and Flux-style models. The CLIP part is patched statically. |

### SEGS tiling

| Node | Description |
|---|---|
| **SEGS Tiling Calculator** | Computes `bbox_size` and `guide_size` for a target sampling resolution. Uses square tiles and rounds to the nearest tile count instead of flooring. |
| **SEGS Tiling Calculator (Advanced)** | Same idea with independent tile width and height, and it accounts for `min_overlap` so the result matches Make Tile SEGS (Advanced). |
| **Make Tile SEGS (Advanced)** | Generates SEGS tiles from an image with configurable overlap, crop factor, irregular masks and optional include/exclude SEGS filters. Requires ComfyUI-Impact-Pack. |
| **clown tile advanced random sizes** | Produces a comma-separated list of tile width/height pairs for tiled samplers, biased toward the fewest possible tiles at a target megapixel count. |

### Utilities

| Node | Description |
|---|---|
| **pick from list (multi)** | Picks items by index from several connected lists, e.g. `1,3`. One output per input socket, so `4,3` reverses the order. An empty index passes all lists through unchanged. Outputs grow and shrink with the number of connected inputs. |

## License

GPL-3.0 — see [LICENSE](LICENSE).
