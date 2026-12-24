from __future__ import annotations

import random
from typing import Any

DEFAULT_SDXL_NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
    "fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, "
    "signature, watermark, username, blurry"
)

DEFAULT_MINIMAX_H3_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DEFAULT_MINIMAX_H3_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_MINIMAX_H3_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
DEFAULT_MINIMAX_H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
DEFAULT_MINIMAX_H3_LORA_4STEP = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
DEFAULT_MINIMAX_H3_LORA_8STEP = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
DEFAULT_ANIME_UPSCALE_MODEL = "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors"
DEFAULT_ANIMA_UNET = "anima-base-v1.0.safetensors"
DEFAULT_ANIMA_CLIP = "qwen_3_06b_base.safetensors"
DEFAULT_ANIMA_VAE = "qwen_image_vae.safetensors"
DEFAULT_ANIMA_TURBO_LORA = "anima-turbo-lora-v0.2.safetensors"


def resolve_seed(seed: int | None) -> int:
    if seed is None or seed < 0:
        return random.SystemRandom().randint(1, 2**50 - 1)
    return int(seed)


def align_multiple(value: int, multiple: int = 8, minimum: int = 64) -> int:
    v = max(minimum, int(value))
    rem = v % multiple
    if rem != 0:
        v += multiple - rem
    return v


def align_minimax_h3_frames(duration_sec: float, fps: int = 24) -> int:
    """Align frame count at ``fps`` up to MiniMax H3's ``17k + 5`` grid."""
    base = max(5, round(float(duration_sec) * int(fps)))
    return base + (5 - (base % 17)) % 17


def build_sdxl_t2i_workflow(
    *,
    prompt: str,
    checkpoint: str,
    negative_prompt: str = DEFAULT_SDXL_NEGATIVE,
    width: int = 832,
    height: int = 1216,
    steps: int = 28,
    cfg: float = 5.5,
    sampler_name: str = "euler_ancestral",
    scheduler: str = "normal",
    seed: int | None = None,
    v_prediction: bool = False,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    filename_prefix: str = "image/KiraStudio_T2I",
) -> dict[str, Any]:
    """Build a generic ComfyUI API-format SDXL Text-to-Image workflow."""
    w = align_multiple(width, multiple=8, minimum=64)
    h = align_multiple(height, multiple=8, minimum=64)
    resolved_seed = resolve_seed(seed)

    workflow: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        },
    }

    model_ref: list[Any] = ["1", 0]
    if v_prediction:
        workflow["12"] = {
            "class_type": "ModelSamplingDiscrete",
            "inputs": {
                "model": ["1", 0],
                "sampling": "v_prediction",
                "zsnr": True,
            },
        }
        model_ref = ["12", 0]

    workflow["5"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": resolved_seed,
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
            "denoise": 1.0,
        },
    }
    workflow["6"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
    }

    image_ref: list[Any] = ["6", 0]
    if enable_upscale:
        workflow["7"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},
        }
        workflow["8"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["7", 0], "image": image_ref},
        }
        image_ref = ["8", 0]

    workflow["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image_ref, "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_i2i_workflow(
    *,
    prompt: str,
    checkpoint: str,
    image_name: str,
    negative_prompt: str = DEFAULT_SDXL_NEGATIVE,
    width: int | None = None,
    height: int | None = None,
    steps: int = 24,
    cfg: float = 5.5,
    denoise: float = 0.65,
    sampler_name: str = "euler_ancestral",
    scheduler: str = "normal",
    seed: int | None = None,
    v_prediction: bool = False,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    filename_prefix: str = "image/KiraStudio_I2I",
) -> dict[str, Any]:
    """Build a generic ComfyUI API-format SDXL Image-to-Image workflow."""
    resolved_seed = resolve_seed(seed)
    clamped_denoise = max(0.05, min(1.0, float(denoise)))

    workflow: dict[str, Any] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["1", 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
        },
    }

    model_ref: list[Any] = ["1", 0]
    if v_prediction:
        workflow["12"] = {
            "class_type": "ModelSamplingDiscrete",
            "inputs": {
                "model": ["1", 0],
                "sampling": "v_prediction",
                "zsnr": True,
            },
        }
        model_ref = ["12", 0]

    pixels_ref: list[Any] = ["4", 0]
    if width is not None and height is not None and int(width) > 0 and int(height) > 0:
        w = align_multiple(width, multiple=8, minimum=64)
        h = align_multiple(height, multiple=8, minimum=64)
        workflow["11"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["4", 0],
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "center",
            },
        }
        pixels_ref = ["11", 0]

    workflow["5"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": pixels_ref, "vae": ["1", 2]},
    }
    workflow["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": resolved_seed,
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["5", 0],
            "denoise": clamped_denoise,
        },
    }
    workflow["7"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
    }

    image_ref: list[Any] = ["7", 0]
    if enable_upscale:
        workflow["8"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},
        }
        workflow["9"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["8", 0], "image": image_ref},
        }
        image_ref = ["9", 0]

    workflow["10"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image_ref, "filename_prefix": filename_prefix},
    }
    return workflow


def build_minimax_h3_i2v_workflow(
    *,
    prompt: str,
    first_frame_name: str | None = None,
    last_frame_name: str | None = None,
    width: int = 768,
    height: int = 768,
    duration_sec: float = 5.0,
    fps: int = 24,
    turbo_mode: bool = True,
    turbo_steps: int = 4,
    turbo_lora_name: str | None = None,
    turbo_strength: float = 1.05,
    base_steps: int = 20,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    unet_name: str = DEFAULT_MINIMAX_H3_UNET,
    clip_name: str = DEFAULT_MINIMAX_H3_CLIP,
    video_vae_name: str = DEFAULT_MINIMAX_H3_VIDEO_VAE,
    audio_vae_name: str = DEFAULT_MINIMAX_H3_AUDIO_VAE,
    attention_backend: str = "comfy kitchen attention",
    seed: int | None = None,
    filename_prefix: str = "video/KiraStudio_MiniMax_H3",
) -> dict[str, Any]:
    """Build a flattened ComfyUI API-format MiniMax H3 I2V workflow matching the 26-node subgraph."""
    w = align_multiple(width, multiple=32, minimum=32)
    h = align_multiple(height, multiple=32, minimum=32)
    frame_count = align_minimax_h3_frames(duration_sec, fps=fps)
    resolved_seed = resolve_seed(seed)

    use_turbo = bool(turbo_mode and turbo_steps in (4, 8))
    if use_turbo:
        selected_lora = turbo_lora_name or (
            DEFAULT_MINIMAX_H3_LORA_4STEP if turbo_steps == 4 else DEFAULT_MINIMAX_H3_LORA_8STEP
        )
        effective_steps = int(turbo_steps)
    else:
        selected_lora = None
        effective_steps = max(1, int(base_steps))

    workflow: dict[str, Any] = {
        "6": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": video_vae_name},
        },
        "13": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "24": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": audio_vae_name},
        },
        "15": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": resolved_seed},
        },
        "17": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        },
    }

    model_ref: list[Any] = ["6", 0]
    if use_turbo and selected_lora:
        workflow["121"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["6", 0],
                "lora_name": selected_lora,
                "strength_model": float(turbo_strength),
            },
        }
        model_ref = ["121", 0]

    workflow["128"] = {
        "class_type": "ModelAttentionBackend",
        "inputs": {"model": model_ref, "attention": attention_backend},
    }

    h3_inputs: dict[str, Any] = {
        "clip": ["13", 0],
        "vae": ["11", 0],
        "prompt": prompt,
        "width": w,
        "height": h,
        "length": frame_count,
    }
    if first_frame_name:
        workflow["114"] = {
            "class_type": "LoadImage",
            "inputs": {"image": first_frame_name},
        }
        h3_inputs["first_frame"] = ["114", 0]
    if last_frame_name:
        workflow["115"] = {
            "class_type": "LoadImage",
            "inputs": {"image": last_frame_name},
        }
        h3_inputs["last_frame"] = ["115", 0]

    workflow["104"] = {
        "class_type": "MiniMaxH3ImageToVideo",
        "inputs": h3_inputs,
    }
    workflow["16"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": ["128", 0], "conditioning": ["104", 0]},
    }
    workflow["9"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": ["128", 0],
            "scheduler": "simple",
            "steps": effective_steps,
            "denoise": 1.0,
        },
    }
    workflow["14"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["15", 0],
            "guider": ["16", 0],
            "sampler": ["17", 0],
            "sigmas": ["9", 0],
            "latent_image": ["104", 1],
        },
    }
    workflow["10"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["14", 0], "vae": ["11", 0]},
    }
    workflow["23"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {"samples": ["14", 0], "vae": ["24", 0]},
    }

    images_ref: list[Any] = ["10", 0]
    if enable_upscale:
        workflow["130"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},
        }
        workflow["131"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["130", 0], "image": images_ref},
        }
        images_ref = ["131", 0]

    workflow["91"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": images_ref,
            "audio": ["23", 0],
            "fps": float(fps),
            "bit_depth": 8,
            "color_space": "sRGB",
        },
    }
    workflow["92"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["91", 0],
            "filename_prefix": filename_prefix,
            "format": "auto",
            "codec": "auto",
        },
    }
    return workflow


def build_anima_t2i_workflow(
    *,
    prompt: str,
    negative_prompt: str = DEFAULT_SDXL_NEGATIVE,
    width: int = 1024,
    height: int = 1024,
    steps: int = 30,
    cfg: float = 4.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int | None = None,
    enable_turbo: bool = False,
    turbo_lora_name: str = DEFAULT_ANIMA_TURBO_LORA,
    turbo_strength: float = 1.0,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    unet_name: str = DEFAULT_ANIMA_UNET,
    clip_name: str = DEFAULT_ANIMA_CLIP,
    vae_name: str = DEFAULT_ANIMA_VAE,
    filename_prefix: str = "image/KiraStudio_Anima_T2I",
) -> dict[str, Any]:
    """Build a ComfyUI API-format Anima v1.0 Text-to-Image workflow."""
    w = align_multiple(width, multiple=8, minimum=64)
    h = align_multiple(height, multiple=8, minimum=64)
    resolved_seed = resolve_seed(seed)

    workflow: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
    }
    model_ref: list[Any] = ["1", 0]
    if enable_turbo and turbo_lora_name:
        workflow["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": turbo_lora_name,
                "strength_model": float(turbo_strength),
            },
        }
        model_ref = ["2", 0]

    workflow["3"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": clip_name, "type": "stable_diffusion", "device": "default"},
    }
    workflow["4"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": vae_name},
    }
    workflow["5"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": prompt, "clip": ["3", 0]},
    }
    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": negative_prompt, "clip": ["3", 0]},
    }
    workflow["7"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": w, "height": h, "batch_size": 1},
    }
    workflow["8"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": resolved_seed,
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["7", 0],
            "denoise": 1.0,
        },
    }
    workflow["9"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["8", 0], "vae": ["4", 0]},
    }

    image_ref: list[Any] = ["9", 0]
    if enable_upscale:
        workflow["10"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},
        }
        workflow["11"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["10", 0], "image": image_ref},
        }
        image_ref = ["11", 0]

    workflow["12"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image_ref, "filename_prefix": filename_prefix},
    }
    return workflow


def build_anima_i2i_workflow(
    *,
    prompt: str,
    image_name: str,
    negative_prompt: str = DEFAULT_SDXL_NEGATIVE,
    width: int | None = None,
    height: int | None = None,
    steps: int = 30,
    cfg: float = 4.0,
    denoise: float = 0.65,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    seed: int | None = None,
    enable_turbo: bool = False,
    turbo_lora_name: str = DEFAULT_ANIMA_TURBO_LORA,
    turbo_strength: float = 1.0,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    unet_name: str = DEFAULT_ANIMA_UNET,
    clip_name: str = DEFAULT_ANIMA_CLIP,
    vae_name: str = DEFAULT_ANIMA_VAE,
    filename_prefix: str = "image/KiraStudio_Anima_I2I",
) -> dict[str, Any]:
    """Build a ComfyUI API-format Anima v1.0 Image-to-Image workflow."""
    resolved_seed = resolve_seed(seed)
    clamped_denoise = max(0.05, min(1.0, float(denoise)))

    workflow: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
    }
    model_ref: list[Any] = ["1", 0]
    if enable_turbo and turbo_lora_name:
        workflow["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": turbo_lora_name,
                "strength_model": float(turbo_strength),
            },
        }
        model_ref = ["2", 0]

    workflow["3"] = {
        "class_type": "CLIPLoader",
        "inputs": {"clip_name": clip_name, "type": "stable_diffusion", "device": "default"},
    }
    workflow["4"] = {
        "class_type": "VAELoader",
        "inputs": {"vae_name": vae_name},
    }
    workflow["5"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": prompt, "clip": ["3", 0]},
    }
    workflow["6"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": negative_prompt, "clip": ["3", 0]},
    }
    workflow["7"] = {
        "class_type": "LoadImage",
        "inputs": {"image": image_name},
    }

    pixels_ref: list[Any] = ["7", 0]
    if width is not None and height is not None and int(width) > 0 and int(height) > 0:
        w = align_multiple(width, multiple=8, minimum=64)
        h = align_multiple(height, multiple=8, minimum=64)
        workflow["13"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["7", 0],
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "center",
            },
        }
        pixels_ref = ["13", 0]

    workflow["8"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": pixels_ref, "vae": ["4", 0]},
    }
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": resolved_seed,
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["8", 0],
            "denoise": clamped_denoise,
        },
    }
    workflow["10"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["9", 0], "vae": ["4", 0]},
    }

    image_ref: list[Any] = ["10", 0]
    if enable_upscale:
        workflow["11"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model},
        }
        workflow["12"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["11", 0], "image": image_ref},
        }
        image_ref = ["12", 0]

    workflow["14"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image_ref, "filename_prefix": filename_prefix},
    }
    return workflow


def build_minimax_h3_t2v_workflow(
    *,
    prompt: str,
    width: int = 960,
    height: int = 544,
    duration_sec: float = 5.0,
    fps: int = 24,
    turbo_mode: bool = True,
    turbo_steps: int = 4,
    turbo_lora_name: str | None = None,
    turbo_strength: float = 1.05,
    base_steps: int = 20,
    enable_upscale: bool = False,
    upscale_model: str = DEFAULT_ANIME_UPSCALE_MODEL,
    unet_name: str = DEFAULT_MINIMAX_H3_UNET,
    clip_name: str = DEFAULT_MINIMAX_H3_CLIP,
    video_vae_name: str = DEFAULT_MINIMAX_H3_VIDEO_VAE,
    audio_vae_name: str = DEFAULT_MINIMAX_H3_AUDIO_VAE,
    attention_backend: str = "comfy kitchen attention",
    seed: int | None = None,
    filename_prefix: str = "video/KiraStudio_MiniMax_H3_T2V",
) -> dict[str, Any]:
    """Build a ComfyUI API-format MiniMax H3 Text-to-Video workflow."""
    return build_minimax_h3_i2v_workflow(
        prompt=prompt,
        first_frame_name=None,
        last_frame_name=None,
        width=width,
        height=height,
        duration_sec=duration_sec,
        fps=fps,
        turbo_mode=turbo_mode,
        turbo_steps=turbo_steps,
        turbo_lora_name=turbo_lora_name,
        turbo_strength=turbo_strength,
        base_steps=base_steps,
        enable_upscale=enable_upscale,
        upscale_model=upscale_model,
        unet_name=unet_name,
        clip_name=clip_name,
        video_vae_name=video_vae_name,
        audio_vae_name=audio_vae_name,
        attention_backend=attention_backend,
        seed=seed,
        filename_prefix=filename_prefix,
    )
