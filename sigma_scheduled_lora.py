import logging

import torch
import folder_paths
import comfy.sd
import comfy.utils
import comfy.lora


class SigmaScheduledLora:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "strength_clip": ("FLOAT", {"default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01}),
                "sigma_schedule": ("SIGMAS",),
            },
            "optional": {
                "clip": ("CLIP",),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("MODEL", "CLIP")
    FUNCTION = "apply_scheduled_lora"
    CATEGORY = "custom/lora"

    def apply_scheduled_lora(self, model, lora_name, strength_model, strength_clip, sigma_schedule, clip=None):
        out_clip = clip if clip is not None else None

        if strength_model == 0.0 and strength_clip == 0.0:
            return (model, out_clip)

        lora_path = folder_paths.get_full_path("loras", lora_name)
        if lora_path is None:
            return (model, out_clip)

        lora = comfy.utils.load_torch_file(lora_path, safe_load=True)

        # 1. Patch CLIP statically if connected
        if clip is not None and strength_clip != 0.0:
            _, out_clip = comfy.sd.load_lora_for_models(None, clip, lora, 0.0, strength_clip)

        # 2. Extract step schedule array
        if isinstance(sigma_schedule, torch.Tensor):
            schedule_list = sigma_schedule.detach().cpu().flatten().tolist()
        elif isinstance(sigma_schedule, (list, tuple)):
            schedule_list = [float(x) for x in sigma_schedule]
        else:
            schedule_list = []

        # SIGMAS carry the noise level (0..sigma_max), not the LoRA strength.
        # Normalize on the largest value so strength_model stays the upper bound,
        # then drop the final end-sigma which is not a sampling step of its own.
        if len(schedule_list) > 1:
            sigma_max = max(schedule_list)
            if sigma_max > 0:
                schedule_list = [s / sigma_max for s in schedule_list]
            schedule_list = schedule_list[:-1]

        total_scheduled_steps = len(schedule_list)
        model_lora = model.clone()

        if strength_model != 0.0:
            named_params = dict(model_lora.model.named_parameters())
            key_map = comfy.lora.model_lora_keys_unet(model_lora.model, {})

            # Group raw LoRA tensors by base layer key
            grouped_lora = {}
            for k, v in lora.items():
                if ".lora_up.weight" in k:
                    base_k = k.replace(".lora_up.weight", "")
                    grouped_lora.setdefault(base_k, {})["up"] = v
                elif ".lora_down.weight" in k:
                    base_k = k.replace(".lora_down.weight", "")
                    grouped_lora.setdefault(base_k, {})["down"] = v
                elif ".alpha" in k:
                    base_k = k.replace(".alpha", "")
                    grouped_lora.setdefault(base_k, {})["alpha"] = v

            # Helper function to resolve parameter targets directly in PyTorch module
            def find_param(base_k):
                if base_k in key_map:
                    target_k = key_map[base_k]
                    if target_k in named_params:
                        return named_params[target_k]
                    if target_k + ".weight" in named_params:
                        return named_params[target_k + ".weight"]

                for cand in [base_k, base_k + ".weight"]:
                    if cand in named_params:
                        return named_params[cand]

                clean_k = base_k
                prefixes = ["lora_unet_", "lora_te_", "diffusion_model.", "model.diffusion_model.", "model."]
                for prefix in prefixes:
                    if clean_k.startswith(prefix):
                        clean_k = clean_k[len(prefix):]
                        break

                cands = [
                    clean_k,
                    clean_k + ".weight",
                    "diffusion_model." + clean_k,
                    "diffusion_model." + clean_k + ".weight",
                    "model." + clean_k,
                    "model." + clean_k + ".weight",
                ]
                for cand in cands:
                    if cand in named_params:
                        return named_params[cand]

                dot_k = clean_k.replace("_", ".")
                dot_cands = [
                    dot_k,
                    dot_k + ".weight",
                    "diffusion_model." + dot_k,
                    "diffusion_model." + dot_k + ".weight",
                ]
                for cand in dot_cands:
                    if cand in named_params:
                        return named_params[cand]

                for p_name, param in named_params.items():
                    if p_name.endswith(clean_k + ".weight") or p_name.endswith(clean_k):
                        return param

                return None

            # Pre-compute static delta matrices per layer
            patches = []
            for base_k, weights in grouped_lora.items():
                if "up" not in weights or "down" not in weights:
                    continue

                up = weights["up"]
                down = weights["down"]
                alpha = weights.get("alpha", None)

                param = find_param(base_k)
                if param is None:
                    continue

                delta = None
                if len(up.shape) == 2 and len(down.shape) == 2:
                    delta = torch.matmul(up, down)
                elif len(up.shape) == 4 and len(down.shape) == 4:
                    delta = torch.nn.functional.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)

                if delta is not None:
                    rank = down.shape[0]
                    scale = (float(alpha) / float(rank)) if (alpha is not None and rank > 0) else 1.0
                    delta = delta * scale
                    patches.append((param, delta))

            logging.info(f"[SigmaScheduledLora] Bound {len(patches)} layers directly to PyTorch model parameters for {lora_name}.")

            # Execution state container
            state = {
                "last_scale": 0.0,
                "current_step": 0,
                "last_sigma": None,
                "patches": patches,
            }

            prev_wrapper = model_lora.model_options.get("model_function_wrapper", None)

            def set_scale(scale):
                diff = scale - state["last_scale"]
                if diff != 0.0:
                    for param, delta in state["patches"]:
                        param.data.add_(delta.to(device=param.device, dtype=param.dtype), alpha=diff)
                    state["last_scale"] = scale

            def step_lora_wrapper(apply_model, args):
                transformer_options = args.get("c", {}).get("transformer_options", {})
                current_sigma = transformer_options.get("sigmas", None)

                # transformer_options carries no step index, and a batch split calls
                # this wrapper more than once per step, so only count a new step
                # when the sigma value actually changes.
                if current_sigma is None:
                    state["current_step"] += 1
                else:
                    prev = state["last_sigma"]
                    if prev is None:
                        state["current_step"] = 0
                    elif not torch.equal(prev, current_sigma):
                        # Sigmas fall monotonically during sampling, so a rising
                        # value means a new run started and the counter restarts.
                        if float(current_sigma) > float(prev):
                            state["current_step"] = 0
                        else:
                            state["current_step"] += 1
                    state["last_sigma"] = current_sigma

                step = state["current_step"]
                step_weight = schedule_list[step] if step < total_scheduled_steps else 0.0
                set_scale(strength_model * step_weight)

                try:
                    if prev_wrapper is not None:
                        return prev_wrapper(apply_model, args)
                    return apply_model(args["input"], args["timestep"], **args["c"])
                finally:
                    # model.clone() shares its parameters with the original model, so
                    # a scale left in place would stack on every later run.
                    set_scale(0.0)

            model_lora.model_options["model_function_wrapper"] = step_lora_wrapper

        return (model_lora, out_clip)
