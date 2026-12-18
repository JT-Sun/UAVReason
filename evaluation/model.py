from contextlib import ExitStack
import os
import json
import math
import numpy as np
import argparse
from copy import deepcopy
from typing import List, Optional, Tuple
from datetime import datetime
import inspect

import torch
from PIL import Image
from accelerate import init_empty_weights

from data.transforms import ImageTransform
from data.data_utils import pil_img2rgb, add_special_tokens
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from modeling.bagel.qwen2_navit import NaiveCache
from modeling.autoencoder import load_ae

def _hcat_resize_same_height(imgs):
    """横向拼接：统一到相同高度后水平拼接。"""
    if len(imgs) == 1:
        return imgs[0]
    h = max(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.BICUBIC) for im in imgs]
    total_w = sum(im.width for im in resized)
    canvas = Image.new("RGB", (total_w, h))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width
    return canvas

def _vcat_resize_same_width(imgs):
    """纵向拼接：统一到相同宽度后垂直拼接。"""
    if len(imgs) == 1:
        return imgs[0]
    w = max(im.width for im in imgs)
    resized = [im.resize((w, int(im.height * w / im.width)), Image.BICUBIC) for im in imgs]
    total_h = sum(im.height for im in resized)
    canvas = Image.new("RGB", (w, total_h))
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.height
    return canvas

def _depth_rgb_from_npy(npy_path: str,
                        dmax: float = 0.0,
                        pctl: float = 99.5,
                        near_white: bool = True) -> Image.Image:
    """
    读取形如 (H,W) 或 (H,W,1) 的真实深度 npy，映射到 8-bit 灰度并转 RGB。
    - dmax > 0  : 使用绝对上限（以米计）
    - dmax == 0 : 使用分位数 pctl 作为上限
    - near_white: True => 近处更白（与训练侧一致）；False => 近处更黑
    """
    arr = np.load(npy_path, mmap_mode='r').astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    arr[~np.isfinite(arr)] = 0.0
    arr = np.maximum(arr, 0.0)

    if dmax > 0.0:
        hi = float(dmax)
    else:
        valid = arr[arr > 0]
        hi = float(np.percentile(valid, pctl)) if valid.size else 1.0

    arr = np.clip(arr, 0.0, hi) / (hi + 1e-8)  # [0,1]
    if near_white:
        arr = 1.0 - arr

    gray8 = (arr * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(gray8, mode="L").convert("RGB")

def _open_image_any(path: str,
                    depth_dmax: float = 0.0,
                    depth_pctl: float = 99.5,
                    depth_near_white: bool = True) -> Image.Image:
    """
    智能打开器：
      - *.npy => 视作深度图，按训练侧规则可视化为灰度（再转 RGB）
      - 其它 => 常规 PIL 打开并转 RGB
    """
    p = path[7:] if path.startswith("file://") else path
    low = p.lower()
    if low.endswith(".npy"):
        return _depth_rgb_from_npy(p, dmax=depth_dmax, pctl=depth_pctl, near_white=depth_near_white)
    img = Image.open(p).convert("RGB")
    img.load()
    return img

def _seed_all(seed: int = 42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _dtype_from_flag(flag: str) -> torch.dtype:
    flag = flag.lower()
    if flag == 'bf16':
        return torch.bfloat16
    if flag == 'fp16':
        return torch.float16
    if flag == 'fp32':
        return torch.float32
    raise ValueError(f"Unsupported dtype flag: {flag}")

def _now_str() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')






def build_bagel(model_path: str,
                checkpoint: Optional[str],
                max_mem_per_gpu: str = '40GiB',
                dtype_flag: str = 'bf16',
                offload_folder: str = '/tmp/offload',
                image_size: int = 512,          # VAE 生成输出尺寸
                vit_image_size_und: int = 224,  # 理解任务 ViT 输入
                vit_image_size_gen: int = None, # 生成任务 ViT 输入 (None 则默认等于 und)
                load_mode: str = "strict",          # "strict" / "overlay"
                base_checkpoint: str = "",          # overlay 用
                **kwargs):
    """Load a BAGEL model and its image transforms for evaluation."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/GPU is required for Bagel inference.")

    if vit_image_size_gen is None:
        vit_image_size_gen = vit_image_size_und

    print(f"[Bagel Build] Resolution Config:")
    print(f"  - Gen Output (VAE):   {image_size}")
    print(f"  - Understanding ViT:  {vit_image_size_und}")
    print(f"  - Generation ViT:     {vit_image_size_gen}")

    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, 'llm_config.json'))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = 'Qwen2MoTDecoderLayer'

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, 'vit_config.json'))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, 'ae.safetensors'))

    bagel_cfg = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act='gelu_pytorch_tanh',
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model      = SiglipVisionModel(vit_config)
        model          = Bagel(language_model, vit_model, bagel_cfg)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    vae_transform = ImageTransform(1024, image_size, 16)

    vit_transform_und = ImageTransform(980, vit_image_size_und, 14)
    vit_transform_gen = ImageTransform(980, vit_image_size_gen, 14)

    visible_gpus = [0]

    ckpt = checkpoint or os.path.join(model_path, 'ema.safetensors')
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    dtype = _dtype_from_flag(dtype_flag)
    ft_ckpt = checkpoint or os.path.join(model_path, 'ema.safetensors')
    if not os.path.isfile(ft_ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ft_ckpt}")

    lm = (load_mode or "strict").lower().strip()
    if lm not in ["strict", "overlay"]:
        raise ValueError(f"Unknown load_mode: {load_mode}")

    from safetensors import safe_open
    from accelerate.utils import set_module_tensor_to_device

    expected = model.state_dict()
    device = torch.device("cuda:0")
    with ExitStack() as stack:
        tuned = stack.enter_context(safe_open(ft_ckpt, framework="pt", device="cpu"))
        tuned_keys = set(tuned.keys())
        missing = set(expected) - tuned_keys
        extra = tuned_keys - set(expected)
        base = None
        if extra or (missing and lm == "strict"):
            raise RuntimeError(f"Checkpoint key mismatch: missing={len(missing)}, extra={len(extra)}")
        if missing:
            allowed = {"vae2llm", "llm2vae", "time_embedder", "latent_pos_embed"}
            if any(key.split(".")[0] not in allowed for key in missing):
                raise RuntimeError(f"Checkpoint is missing required tensors: {sorted(missing)}")
            base_path = base_checkpoint or os.path.join(model_path, "ema.safetensors")
            base = stack.enter_context(safe_open(base_path, framework="pt", device="cpu"))
            if not missing.issubset(base.keys()):
                raise RuntimeError("The base checkpoint does not supply all missing tensors")
        for index, key in enumerate(sorted(expected)):
            value = (base if key in missing else tuned).get_tensor(key)
            if value.shape != expected[key].shape:
                raise ValueError(f"Shape mismatch for {key}")
            set_module_tensor_to_device(model, key, device, value=value, dtype=dtype)
            if index % 100 == 0:
                print(f"[Model load] {index}/{len(expected)} tensors", flush=True)
    model = model.to(device).eval()
    for module in model.modules():
        if hasattr(module, "original_inv_freq") and hasattr(module, "inv_freq"):
            module.original_inv_freq = module.inv_freq

    return model, vae_model, tokenizer, new_token_ids, visible_gpus, vae_transform, vit_transform_und, vit_transform_gen
