#!/usr/bin/env python3
"""UAVReason inference and evaluation."""

import os, json, argparse, subprocess, shlex, random, pathlib, re, datetime, gc, time, traceback
import numpy as np
from PIL import Image

import torch
from contextlib import nullcontext
import sys
import hashlib

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

def _pbar(iterable, total=None, desc=""):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, ncols=100, leave=False)


def _ensure(d): os.makedirs(d, exist_ok=True)

def _stem0(p): return os.path.splitext(os.path.basename(p))[0]

def _read_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def _run_capture(cmd):
    print("[CMD]", cmd)
    pieces = shlex.split(cmd)
    pieces[:2] = [sys.executable, str(pathlib.Path(__file__).with_name("metrics.py"))]
    r = subprocess.run(pieces, capture_output=True, text=True, check=True)
    if r.stdout:
        print(r.stdout, end="")
    return r.stdout

def _write_text(p, s):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(s if s is not None else "")

def _write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def _parse_numbers(text, patterns):
    out = {}
    for k, pat in patterns.items():
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            try:
                out[k] = float(m.group(1))
            except:
                pass
    return out

def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except:
        pass

def _autocast_dtype(dtype_flag: str):
    flag = str(dtype_flag).lower()
    if flag == 'bf16': return torch.bfloat16
    if flag == 'fp16': return torch.float16
    return None

def _shard_list(items, num_shards: int, shard_id: int):
    if num_shards <= 1: return list(items)
    out = []
    for idx, x in enumerate(items):
        if idx % num_shards == shard_id:
            out.append(x)
    return out

UAV_CMAP = {
    0: {'name': 'background', 'RGB': [0, 0, 0]},
    1: {'name': 'roof', 'RGB': [119, 11, 32]},
    2: {'name': 'dirt_motor_road', 'RGB': [180, 165, 180]},
    3: {'name': 'paved_motor_road', 'RGB': [128, 64, 128]},
    4: {'name': 'river', 'RGB': [173, 216, 230]},
    5: {'name': 'pool', 'RGB': [0, 80, 100]},
    6: {'name': 'bridge', 'RGB': [150, 100, 100]},
    7: {'name': 'class_7', 'RGB': [150, 120, 90]},
    8: {'name': 'class_8', 'RGB': [70, 70, 70]},
    9: {'name': 'container', 'RGB': [250, 170, 30]},
    10: {'name': 'airstrip', 'RGB': [81, 0, 81]},
    11: {'name': 'traffic_barrier', 'RGB': [102, 102, 156]},
    12: {'name': 'class_12', 'RGB': [190, 153, 153]},
    13: {'name': 'green_field', 'RGB': [107, 142, 35]},
    14: {'name': 'wild_field', 'RGB': [210, 180, 140]},
    15: {'name': 'solar_board', 'RGB': [220, 220, 0]},
    16: {'name': 'umbrella', 'RGB': [153, 153, 153]},
    17: {'name': 'transparent_roof', 'RGB': [0, 0, 90]},
    18: {'name': 'car_park', 'RGB': [250, 170, 160]},
    19: {'name': 'paved_walk', 'RGB': [244, 35, 232]},
    20: {'name': 'sedan', 'RGB': [0, 0, 142]},
    21: {'name': 'class_21', 'RGB': [224, 224, 192]},
    22: {'name': 'class_22', 'RGB': [220, 20, 60]},
    23: {'name': 'class_23', 'RGB': [192, 64, 128]},
    24: {'name': 'truck', 'RGB': [0, 0, 70]},
    25: {'name': 'class_25', 'RGB': [0, 60, 100]},
}

def _write_auto_palette(cmap, out_path, tolerance=22.0, color_space="lab"):
    classes = []
    for cid in sorted(cmap.keys()):
        name = cmap[cid].get("name") or f"class_{cid}"
        rgb = cmap[cid].get("RGB") or [0, 0, 0]
        classes.append({"id": int(cid), "name": name, "anchors": [list(map(int, rgb))]})
    pal = {"classes": classes, "tolerance": float(tolerance), "color_space": color_space.lower()}
    _ensure(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pal, f, ensure_ascii=False, indent=2)
    return out_path

def _palette_load_anchors_lab(palette_json_path):
    with open(palette_json_path, "r", encoding="utf-8") as f:
        pal = json.load(f)
    classes = pal["classes"]
    names, anchors_lab = [], []
    for c in classes:
        name = c.get("name", f"class_{c.get('id', 0)}")
        rgb = c.get("anchors", [[0, 0, 0]])[0]
        pt = Image.new("RGB", (1, 1), tuple(int(v) for v in rgb)).convert("LAB")
        lab = np.array(pt, dtype=np.uint8).reshape(-1).astype(np.float32)
        names.append(name)
        anchors_lab.append(lab)
    anchors_lab = np.stack(anchors_lab, axis=0)
    return len(classes), names, anchors_lab

def _rgb_img_to_lab_np(img_rgb: Image.Image) -> np.ndarray:
    return np.asarray(img_rgb.convert("LAB"), dtype=np.uint8).astype(np.float32)

def _snap_lab_to_dense_index(lab_img: np.ndarray, anchors_lab: np.ndarray):
    diff = lab_img[..., None, :] - anchors_lab[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    idx = np.argmin(dist2, axis=-1).astype(np.uint16)
    return idx

def _snap_file_rgb_to_dense_index_optimized(src_png: str, dst_png: str, anchors_lab: np.ndarray):
    im = Image.open(src_png).convert("RGB")
    lab = _rgb_img_to_lab_np(im)
    label = _snap_lab_to_dense_index(lab, anchors_lab)
    if label.max() <= 255:
        Image.fromarray(label.astype(np.uint8), mode="L").save(dst_png)
    else:
        Image.fromarray(label.astype(np.uint16), mode="I;16").save(dst_png)

def _depth_rgb_from_npy(npy_path, dmax=0.0, pctl=99.5, near_white=True):
    arr = np.load(npy_path, mmap_mode='r').astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1: arr = arr[..., 0]
    arr[~np.isfinite(arr)] = 0.0
    arr = np.maximum(arr, 0.0)
    if dmax > 0: hi = float(dmax)
    else:
        valid = arr[arr > 0]
        hi = float(np.percentile(valid, pctl)) if valid.size else 1.0
    arr = np.clip(arr, 0.0, hi) / (hi + 1e-8)
    if near_white: arr = 1.0 - arr
    gray8 = (arr * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(gray8, mode="L").convert("RGB")

def _open_image_any(path, depth_dmax=0.0, depth_pctl=99.5, depth_near_white=True):
    p = path[7:] if str(path).startswith("file://") else path
    if p.lower().endswith(".npy"):
        return _depth_rgb_from_npy(p, dmax=depth_dmax, pctl=depth_pctl, near_white=depth_near_white)
    im = Image.open(p).convert("RGB")
    return im

def _exists_answer(out_dir, imgs, frames, stem=None):
    if stem: s = stem
    else: s = _stem0(imgs[0])
    tag = "2f" if frames == 2 else "1f"
    return os.path.exists(os.path.join(out_dir, f"{s}_answer_{tag}.txt"))

def _exists_caption_txt(out_dir, img, stem=None):
    if stem: s = stem
    else: s = _stem0(img)
    return os.path.exists(os.path.join(out_dir, f"{s}.txt"))

def _exists_i2i(out_dir, imgs, stem=None):
    if stem: s = stem
    else: s = _stem0(imgs[0])
    return os.path.exists(os.path.join(out_dir, f"{s}_i2i.json"))

def _sample_missing(records, is_done_fn, sample_k, seed):
    missing = [rec for rec in records if not is_done_fn(rec[0], rec[2])]
    skipped = len(records) - len(missing)
    if sample_k and len(missing) > sample_k:
        rnd = random.Random(seed)
        missing = rnd.sample(missing, sample_k)
    return missing, skipped

def _parse_user_content(user_list):
    imgs, prompt = [], None
    for piece in user_list:
        if piece.get("type") == "image": imgs.append(piece["image"])
        elif piece.get("type") == "text": prompt = piece["text"]
    def key_fn(p):
        low = p.lower()
        if low.endswith(".npy"): return (0, p)
        if low.endswith(".png"): return (1, p)
        return (2, p)
    return sorted(imgs, key=key_fn), prompt

def _iter_infer_records(jsonl_path):
    if not jsonl_path or not os.path.isfile(jsonl_path): return
    for obj in _read_jsonl(jsonl_path):
        if "images" in obj and "prompt" in obj:
            yield obj["images"], obj["prompt"], obj.get("stem")
        else:
            try:
                user = obj["conversations"][0]["content"]
                imgs, prompt = _parse_user_content(user)
                meta = obj.get("meta", {})
                stem = meta.get("stem") or (meta.get("stem_pair", [None, None])[0] if isinstance(meta.get("stem_pair"), list) else None)
                if imgs and prompt: yield imgs, prompt, stem
            except: continue


def _eval_vqa(gt_jsonl, pred_dir, task, metrics_dir, summary):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    out = _run_capture(f'python metrics.py vqa --gt {shlex.quote(str(gt_jsonl))} --pred-dir {shlex.quote(str(pred_dir))} --task {task}')
    _write_text(log, out)
    nums = _parse_numbers(out, {"EM": r"(?:EM|Exact\s*Match)\s*[:=]\s*([0-9]*\.?[0-9]+)", "F1": r"(?:F1|Token-?F1)\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_caption(gt_jsonl, pred_dir, metrics_dir, summary):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = "caption"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    out = _run_capture(f'python metrics.py caption --gt {shlex.quote(str(gt_jsonl))} --pred-dir {shlex.quote(str(pred_dir))}')
    _write_text(log, out)
    nums = _parse_numbers(out, {"BLEU-4": r"BLEU-?4\s*[:=]\s*([0-9]*\.?[0-9]+)", "CIDEr": r"CIDEr\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_seg(pred_dir, gt_dir, palette_path, tolerance, gt_indexed, color_space, metrics_dir, summary):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = "seg"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    cmd = (f'python metrics.py seg --pred-dir {shlex.quote(str(pred_dir))} --gt-dir {shlex.quote(str(gt_dir))} '
           f'--palette {shlex.quote(str(palette_path))} --tolerance {tolerance} --gt-indexed {str(gt_indexed)} --color-space {color_space}')
    out = _run_capture(cmd)
    _write_text(log, out)
    nums = _parse_numbers(out, {"mIoU": r"(?:mean\s*IoU|mIoU)(?:\s*\([^)]*\))?\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec


def _eval_fid(pred_dir, gt_dir, batch, metrics_dir, summary, tag, inception_local=""):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = f"fid_{tag}"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    extra = f" --inception-local {shlex.quote(str(inception_local))}" if inception_local else ""
    out = _run_capture(f'python metrics.py fid --pred-dir {shlex.quote(str(pred_dir))} --gt-dir {shlex.quote(str(gt_dir))} --batch-size {batch}{extra}')
    _write_text(log, out)
    nums = _parse_numbers(out, {"FID": r"(?:Inception Feature Dist \(FD\)|FID)\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_lpips(pred_dir, gt_dir, batch, metrics_dir, summary, tag, net="alex", weights_dir=""):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = f"lpips_{tag}"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    out = _run_capture(f'python metrics.py lpips --pred-dir {shlex.quote(str(pred_dir))} --gt-dir {shlex.quote(str(gt_dir))} --net {net} --batch-size {batch} --weights-dir {shlex.quote(str(weights_dir))}')
    _write_text(log, out)
    nums = _parse_numbers(out, {"LPIPS": r"(?:^|\b)LPIPS(?:-mean)?\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_clipscore(pred_dir, clip_local, batch, metrics_dir, summary, tag):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = f"clipscore_{tag}"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    out = _run_capture(f'python metrics.py clipscore --pred-dir {shlex.quote(str(pred_dir))} --clip-local {shlex.quote(str(clip_local))} --batch-size {batch}')
    _write_text(log, out)
    nums = _parse_numbers(out, {"CLIPScore": r"CLIP Score\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_paired(pred_dir, gt_dir, batch, metrics_dir, summary, tag, dino_local, vgg_local):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = f"paired_{tag}"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")
    cmd = (f'python metrics.py paired --pred-dir {shlex.quote(str(pred_dir))} --gt-dir {shlex.quote(str(gt_dir))} '
           f'--batch-size {batch} --dino-local {shlex.quote(str(dino_local))} --vgg-local {shlex.quote(str(vgg_local))}')
    out = _run_capture(cmd)
    _write_text(log, out)

    dino = _parse_numbers(out, {"DINOv2": r"DINOv2 Similarity\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    ssim = _parse_numbers(out, {"SSIM": r"SSIM\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    style = _parse_numbers(out, {"Style": r"Style Loss\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    freq = _parse_numbers(out, {"Freq": r"Freq Dist \(LFD\)\s*[:=]\s*([0-9]*\.?[0-9]+)"})
    metrics = {**dino, **ssim, **style, **freq}

    rec = {"task": task, "metrics": metrics, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec

def _eval_kid(pred_dir, gt_dir, batch, metrics_dir, summary, tag, subset_size=50, inception_local=""):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = f"kid_{tag}"
    log = os.path.join(metrics_dir, f"{task}_{ts}.log")

    extra = f" --inception-local {shlex.quote(str(inception_local))}" if inception_local else ""

    cmd = (f'python metrics.py kid --pred-dir {shlex.quote(str(pred_dir))} --gt-dir {shlex.quote(str(gt_dir))} '
           f'--batch-size {batch} --subset-size {subset_size}{extra}')

    out = _run_capture(cmd)
    _write_text(log, out)

    nums = _parse_numbers(out, {
        "KID_mean": r"KID Mean\s*[:=]\s*([0-9]*\.?[0-9]+)",
        "KID_std": r"KID Std\s*[:=]\s*([0-9]*\.?[0-9]+)"
    })

    rec = {"task": task, "metrics": nums, "log": log}
    _write_json(os.path.join(metrics_dir, f"{task}_{ts}.json"), rec)
    summary[task] = rec
_inferencer = None
_vit_tf_und = None
_vit_tf_gen = None

def _teardown():
    global _inferencer
    _inferencer = None
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    time.sleep(0.1)

def _ensure_inferencer(args, force_reload=False):
    global _inferencer, _vit_tf_und, _vit_tf_gen

    if force_reload or _inferencer is None:
        _teardown()
        if args.num_shards > 1 and torch.cuda.is_available():
            gpu_id = args.shard_id % torch.cuda.device_count()
            torch.cuda.set_device(gpu_id)

        from model import build_bagel

        if args.resolution == 512:
            gen_s, vit_und_s, vit_gen_s = 512, 504, 504
        elif args.resolution == 384:
            gen_s, vit_und_s, vit_gen_s = 384, 378, 378
        elif args.resolution == 378:
            gen_s, vit_und_s, vit_gen_s = 256, 378, 224
        elif args.resolution == 448:
            gen_s, vit_und_s, vit_gen_s = 256, 448, 448
        elif args.resolution == 224:
            gen_s, vit_und_s, vit_gen_s = 256, 224, 224
        else:
            print(f"[WARN] Unknown Res {args.resolution}, using default.")
            gen_s, vit_und_s, vit_gen_s = 256, args.resolution, args.resolution

        _model, _vae, _tok, _nids, _, _vae_tf, _vit_tf_und, _vit_tf_gen = build_bagel(
            model_path=args.model_path,
            checkpoint=args.checkpoint,
            max_mem_per_gpu=args.max_mem_per_gpu,
            dtype_flag=args.dtype,
            offload_folder=args.offload_folder,
            image_size=gen_s,
            vit_image_size_und=vit_und_s,
            vit_image_size_gen=vit_gen_s,
            load_mode=getattr(args, "load_mode", "strict"),
            base_checkpoint=getattr(args, "base_checkpoint", ""),
        )

        from inferencer import InterleaveInferencer
        _vae = _vae.to("cuda").eval()
        _inferencer = InterleaveInferencer(_model, _vae, _tok, _vae_tf, _vit_tf_und, _nids)
        try: _model.eval()
        except: pass

    return _inferencer

def _model_has_und(model):
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "visual_und"):
        return bool(cfg.visual_und)
    bc = getattr(model, "bagel_cfg", None)
    if bc is not None and hasattr(bc, "visual_und"):
        return bool(bc.visual_und)
    return True  # 不确定就不拦

def _model_has_gen(model):
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "visual_gen"):
        return bool(cfg.visual_gen)
    bc = getattr(model, "bagel_cfg", None)
    if bc is not None and hasattr(bc, "visual_gen"):
        return bool(bc.visual_gen)
    return True


def run_understanding(args, base_hyp, img, q, ac_dtype, multi_vit_only=False):
    infer = _ensure_inferencer(args, args.reload_per_sample)
    if not _model_has_und(infer.model):
        raise RuntimeError("This checkpoint/model is visual_und=False; use --skip-vqa/--skip-caption or load_mode=overlay with a base full checkpoint.")

    infer.vit_transform = _vit_tf_und
    with torch.inference_mode(), (torch.amp.autocast('cuda', dtype=ac_dtype) if ac_dtype else nullcontext()):
        kw = dict(understanding_output=True, think=args.think, **base_hyp)
        if isinstance(img, list): return infer(images=img, text=q, multi_vit_only=multi_vit_only, **kw)
        return infer(image=img, text=q, **kw)

def run_i2i(args, base_hyp, img, prompt, ac_dtype, multi_vit_only=False, source_vae=True):
    infer = _ensure_inferencer(args, args.reload_per_sample)
    if not _model_has_gen(infer.model):
        raise RuntimeError("This checkpoint/model is visual_gen=False; skip generation tasks or rebuild with --visual-gen.")

    infer.vit_transform = _vit_tf_gen
    with torch.inference_mode(), (torch.amp.autocast('cuda', dtype=ac_dtype) if ac_dtype else nullcontext()):
        kw = dict(think=args.think, **base_hyp)
        kw["source_vae"] = source_vae
        if isinstance(img, list):
            return infer(images=img, text=prompt, multi_vit_only=multi_vit_only, **kw)
        return infer(image=img, text=prompt, **kw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--gt-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)

    ap.add_argument("--clip-local", default="")
    ap.add_argument("--lpips-root", default="")
    ap.add_argument("--inception-local", default="")

    ap.add_argument("--dino-local", default="")
    ap.add_argument("--vgg-local", default="")

    ap.add_argument("--max-mem-per-gpu", default="40GiB")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--offload-folder", default="/tmp/offload")
    ap.add_argument("--reload-per-sample", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--max-think-token-n", type=int, default=1000)
    ap.add_argument("--num-timesteps", type=int, default=50)
    ap.add_argument("--cfg-text-scale", type=float, default=4.0)
    ap.add_argument("--cfg-img-scale", type=float, default=1.0)
    ap.add_argument("--cfg-interval", default="0.4,1.0")
    ap.add_argument("--timestep-shift", type=float, default=3.0)
    ap.add_argument("--cfg-renorm-min", type=float, default=0.0)
    ap.add_argument("--cfg-renorm-type", default="global")
    ap.add_argument("--enable-taylorseer", action="store_true")
    ap.add_argument("--depth-dmax", type=float, default=0.0)
    ap.add_argument("--depth-pctl", type=float, default=99.5)
    ap.add_argument("--depth-near-white", action="store_true")
    ap.add_argument("--palette", default="")
    ap.add_argument("--tolerance", type=float, default=22.0)
    ap.add_argument("--gt-indexed", action="store_true")
    ap.add_argument("--color-space", default="lab")

    ap.add_argument("--dseg-text2rgb-jsonl", default="")
    ap.add_argument("--seg-text2rgb-jsonl", default="")
    ap.add_argument("--d-text2rgb-jsonl", default="")
    ap.add_argument("--rgb2seg-jsonl", default="")
    ap.add_argument("--skip-vqa", action="store_true")
    ap.add_argument("--skip-caption", action="store_true")
    ap.add_argument("--skip-seg", action="store_true")
    ap.add_argument("--skip-fid", action="store_true")
    ap.add_argument("--sample-vqa1f", type=int, default=0)
    ap.add_argument("--sample-vqa2f", type=int, default=0)
    ap.add_argument("--sample-caption", type=int, default=0)
    ap.add_argument("--sample-rgb", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seg-snap", action="store_true")
    ap.add_argument("--seg-vit-only", action="store_true", help="Condition RGB-to-segmentation through ViT only")
    ap.add_argument("--seg-seed-by-stem", action="store_true", help="Derive each segmentation seed from the base seed and frame stem")
    ap.add_argument("--eval-fid", action="store_true")
    ap.add_argument("--eval-lpips", action="store_true")
    ap.add_argument("--eval-clip", action="store_true")
    ap.add_argument("--eval-paired", action="store_true", help="Calculate DINOv2 and SSIM")
    ap.add_argument("--eval-kid", action="store_true", help="Calculate KID")
    ap.add_argument("--kid-subset-size", type=int, default=50)

    ap.add_argument("--metric-batch", type=int, default=64)
    ap.add_argument("--lpips-net", default="alex")
    ap.add_argument("--inference-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Skip inference loops and only run evaluation metrics.")

    ap.add_argument("--visual-gen", action="store_true", help="Build model with visual_gen branch")
    ap.add_argument("--visual-und", action="store_true", help="Build model with visual_und branch")
    ap.add_argument("--load-mode", default="strict", choices=["strict","overlay"])
    ap.add_argument("--base-checkpoint", default="", help="Base full checkpoint used for overlay mode")


    args = ap.parse_args()

    if args.model_path: args.model_path = args.model_path.strip()
    if args.checkpoint: args.checkpoint = args.checkpoint.strip()
    if args.gt_root: args.gt_root = args.gt_root.strip()
    if args.out_root: args.out_root = args.out_root.strip()

    if not args.visual_gen and not args.visual_und:
        args.visual_gen = True
        args.visual_und = True

    _ensure(args.out_root)
    metrics_dir = os.path.join(args.out_root, "metrics")
    _ensure(metrics_dir)
    summary = {}


    _set_seed(args.seed)
    ac_dtype = _autocast_dtype(args.dtype)
    cfg_start, cfg_end = [float(x.strip()) for x in args.cfg_interval.split(',')]
    base_hyp = dict(
        cfg_text_scale=args.cfg_text_scale, cfg_img_scale=args.cfg_img_scale,
        cfg_interval=[cfg_start, cfg_end], timestep_shift=args.timestep_shift,
        num_timesteps=args.num_timesteps, cfg_renorm_min=args.cfg_renorm_min,
        cfg_renorm_type=args.cfg_renorm_type, enable_taylorseer=args.enable_taylorseer,
        max_think_token_n=args.max_think_token_n, do_sample=args.do_sample,
    )

    gt_vqa1f_path = os.path.join(args.gt_root, "gt_vqa1f.jsonl")
    gt_vqa2f_path = os.path.join(args.gt_root, "gt_vqa2f.jsonl")
    gt_cap_path = os.path.join(args.gt_root, "gt_caption.jsonl")
    gt_seg_flat = os.path.join(args.gt_root, "gt_seg_flat")

    gt_vqa2f_IH_path = os.path.join(args.gt_root, "gt_vqa2f_IHeading.jsonl")
    infer_dseg = args.dseg_text2rgb_jsonl or os.path.join(args.gt_root, "infer_dseg_text2rgb.jsonl")
    infer_seg = args.seg_text2rgb_jsonl or os.path.join(args.gt_root, "infer_seg_text2rgb.jsonl")
    infer_d = args.d_text2rgb_jsonl or os.path.join(args.gt_root, "infer_d_text2rgb.jsonl")
    infer_r2s = args.rgb2seg_jsonl or os.path.join(args.gt_root, "infer_rgb2seg.jsonl")

    gt_vqa1f = list(_read_jsonl(gt_vqa1f_path)) if os.path.isfile(gt_vqa1f_path) else []
    gt_vqa2f = list(_read_jsonl(gt_vqa2f_path)) if os.path.isfile(gt_vqa2f_path) else []
    gt_cap = list(_read_jsonl(gt_cap_path)) if os.path.isfile(gt_cap_path) else []

    gt_vqa2f_IH = list(_read_jsonl(gt_vqa2f_IH_path)) if os.path.isfile(gt_vqa2f_IH_path) else []


    out_vqa1f = os.path.join(args.out_root, "vqa1f_pred"); _ensure(out_vqa1f)
    out_vqa2f = os.path.join(args.out_root, "vqa2f_pred"); _ensure(out_vqa2f)
    out_cap = os.path.join(args.out_root, "caption_pred"); _ensure(out_cap)
    out_r2s = os.path.join(args.out_root, "rgb2seg_pred"); _ensure(out_r2s)
    out_dseg = os.path.join(args.out_root, "dseg_text2rgb_pred"); _ensure(out_dseg)
    out_seg = os.path.join(args.out_root, "seg_text2rgb_pred"); _ensure(out_seg)
    out_d = os.path.join(args.out_root, "d_text2rgb_pred"); _ensure(out_d)

    out_vqa2f_IH = os.path.join(args.out_root, "vqa2f_IHeading_pred"); _ensure(out_vqa2f_IH)


    pal_path = args.palette or _write_auto_palette(
        UAV_CMAP, os.path.join(args.out_root, "_auto_palette.json"),
        tolerance=args.tolerance, color_space=args.color_space
    )

    if not args.skip_vqa and gt_vqa1f:
        recs = []
        for idx, it in enumerate(gt_vqa1f):
            stem = _stem0(it["images"][0]) + f"__q{idx:04d}"
            recs.append((it["images"], it["question"], stem))

        todo, skipped = _sample_missing(recs, lambda imgs, stem: _exists_answer(out_vqa1f, imgs, 1, stem), args.sample_vqa1f, args.seed)
        shard_todo = _shard_list(todo, args.num_shards, args.shard_id)
        print(f"[VQA-1F] shard={args.shard_id} count={len(shard_todo)}")

        if not args.eval_only:
            for imgs, q, stem in _pbar(shard_todo, desc="VQA1F"):
                img = _open_image_any(imgs[0], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                out = run_understanding(args, base_hyp, img, q, ac_dtype, False)
                ans = out.get("text", "")
                _write_text(os.path.join(out_vqa1f, f"{stem}_answer_1f.txt"), ans)
                rec = {
                    "mode": "understanding", "images": [imgs[0]],
                    "question": q, "answer": ans,
                    "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                }
                _write_json(os.path.join(out_vqa1f, f"{stem}_answer_1f.json"), rec)

        if not args.inference_only and args.shard_id == 0:
            _eval_vqa(gt_vqa1f_path, out_vqa1f, "vqa1f", metrics_dir, summary)

    if not args.skip_vqa and gt_vqa2f:
        recs = []
        for idx, it in enumerate(gt_vqa2f):
            stem = _stem0(it["images"][0]) + f"__q{idx:04d}"
            recs.append((it["images"], it["question"], stem))

        todo, skipped = _sample_missing(recs, lambda imgs, stem: _exists_answer(out_vqa2f, imgs, 2, stem), args.sample_vqa2f, args.seed)
        shard_todo = _shard_list(todo, args.num_shards, args.shard_id)
        print(f"[VQA-2F] shard={args.shard_id} count={len(shard_todo)}")

        if not args.eval_only:
            for imgs, q, stem in _pbar(shard_todo, desc="VQA2F"):
                im0 = _open_image_any(imgs[0], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                im1 = _open_image_any(imgs[1], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                out = run_understanding(args, base_hyp, [im0, im1], q, ac_dtype, True)
                ans = out.get("text", "")
                _write_text(os.path.join(out_vqa2f, f"{stem}_answer_2f.txt"), ans)
                rec = {
                    "mode": "understanding", "images": imgs[:2],
                    "question": q, "answer": ans,
                    "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                }
                _write_json(os.path.join(out_vqa2f, f"{stem}_answer_2f.json"), rec)

        if not args.inference_only and args.shard_id == 0:
            _eval_vqa(gt_vqa2f_path, out_vqa2f, "vqa2f", metrics_dir, summary)

    if not args.skip_vqa and gt_vqa2f_IH:
        recs = []
        for idx, it in enumerate(gt_vqa2f_IH):
            stem = _stem0(it["images"][0]) + f"__q{idx:04d}"
            recs.append((it["images"], it["question"], stem))

        todo, skipped = _sample_missing(
            recs,
            lambda imgs, stem: _exists_answer(out_vqa2f_IH, imgs, 2, stem),
            args.sample_vqa2f,
            args.seed
        )
        shard_todo = _shard_list(todo, args.num_shards, args.shard_id)
        print(f"[VQA-2F-IHeading] shard={args.shard_id} count={len(shard_todo)}")

        if not args.eval_only:
            for imgs, q, stem in _pbar(shard_todo, desc="VQA2F_IHeading"):
                im0 = _open_image_any(imgs[0], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                im1 = _open_image_any(imgs[1], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                out = run_understanding(args, base_hyp, [im0, im1], q, ac_dtype, True)
                ans = out.get("text", "")
                _write_text(os.path.join(out_vqa2f_IH, f"{stem}_answer_2f.txt"), ans)
                rec = {
                    "mode": "understanding", "images": imgs[:2],
                    "question": q, "answer": ans,
                    "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                }
                _write_json(os.path.join(out_vqa2f_IH, f"{stem}_answer_2f.json"), rec)

        if not args.inference_only and args.shard_id == 0:
            _eval_vqa(gt_vqa2f_IH_path, out_vqa2f_IH, "vqa2f_IHeading", metrics_dir, summary)

    if not args.skip_caption and gt_cap:
        recs = []
        for x in gt_cap:
             stem = _stem0(x["image"])
             recs.append(([x["image"]], x.get("prompt", "Describe..."), stem))

        missing, _ = _sample_missing(recs, lambda imgs, stem: _exists_caption_txt(out_cap, imgs[0], stem), args.sample_caption, args.seed)
        shard_missing = _shard_list(missing, args.num_shards, args.shard_id)
        print(f"[Caption] shard={args.shard_id} count={len(shard_missing)}")

        if not args.eval_only:
            for imgs, prompt, stem in _pbar(shard_missing, desc="Cap"):
                img = imgs[0]
                im = _open_image_any(img, args.depth_dmax, args.depth_pctl, args.depth_near_white)
                out = run_understanding(args, base_hyp, im, prompt, ac_dtype, False)
                ans = out.get("text", "")
                _write_text(os.path.join(out_cap, f"{stem}.txt"), ans)

        if not args.inference_only and args.shard_id == 0:
            _eval_caption(gt_cap_path, out_cap, metrics_dir, summary)

    if not args.skip_seg and os.path.isfile(infer_r2s) and os.path.isdir(gt_seg_flat):
        recs = list(_iter_infer_records(infer_r2s))
        todo, _ = _sample_missing(recs, lambda imgs, stem: _exists_i2i(out_r2s, imgs, stem), args.sample_rgb, args.seed)
        shard_todo = _shard_list(todo, args.num_shards, args.shard_id)
        print(f"[rgb2seg] shard={args.shard_id} count={len(shard_todo)}")
        pred_idx_dir = os.path.join(args.out_root, "rgb2seg_pred_idx")
        _ensure(pred_idx_dir)

        if args.seg_snap:
            C, names, anchors_lab = _palette_load_anchors_lab(pal_path)

        if not args.eval_only:
            for imgs, prompt, stem in _pbar(shard_todo, desc="Seg"):
                try:
                    im = _open_image_any(imgs[0], args.depth_dmax, args.depth_pctl, args.depth_near_white)
                    if args.seg_seed_by_stem:
                        seed = int(hashlib.sha256(f"{args.seed}:{stem}".encode()).hexdigest()[:8], 16)
                        _set_seed(seed)
                    out = run_i2i(args, base_hyp, im, prompt, ac_dtype, source_vae=not args.seg_vit_only)
                    tgt = out.get("image", None)
                    if tgt:
                        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                        out_p = os.path.join(out_r2s, f"{stem}_i2i_{ts}.png")
                        tgt.save(out_p)
                        if args.seg_snap:
                            out_idx = os.path.join(pred_idx_dir, f"{stem}_idx.png")
                            _snap_file_rgb_to_dense_index_optimized(out_p, out_idx, anchors_lab)
                        _write_json(os.path.join(out_r2s, f"{stem}_i2i.json"), {"stem": stem, "prompt":prompt, "output":out_p})
                    else:
                        raise RuntimeError(f"No segmentation output for {stem}")
                except Exception as exc:
                    raise RuntimeError(f"Segmentation inference failed for {stem}: {exc}") from exc

        if not args.inference_only and args.shard_id == 0:
            if args.seg_snap:
                _eval_seg(pred_idx_dir, gt_seg_flat, pal_path, args.tolerance, False, args.color_space, metrics_dir, summary)
            else:
                _eval_seg(out_r2s, gt_seg_flat, pal_path, args.tolerance, False, args.color_space, metrics_dir, summary)

    def _run_gen_task(infer_f, gt_subdir, out_dir, tag, multi_vit=False):
        if os.path.isfile(infer_f) and os.path.isdir(os.path.join(args.gt_root, gt_subdir)):
            recs = list(_iter_infer_records(infer_f))
            todo, _ = _sample_missing(recs, lambda imgs, stem: _exists_i2i(out_dir, imgs, stem), args.sample_rgb, args.seed)
            shard_todo = _shard_list(todo, args.num_shards, args.shard_id)
            print(f"[{tag}] shard={args.shard_id} count={len(shard_todo)}")

            if not args.eval_only:
                for imgs, prompt, stem in _pbar(shard_todo, desc=tag):
                    ims = [_open_image_any(p, args.depth_dmax, args.depth_pctl, args.depth_near_white) for p in imgs]
                    if not multi_vit: ims = ims[0]
                    else: ims = ims[:2]
                    out = run_i2i(args, base_hyp, ims, prompt, ac_dtype, multi_vit)
                    tgt = out.get("image", None)
                    if tgt:
                        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                        out_p = os.path.join(out_dir, f"{stem}_i2i_{ts}.png")
                        tgt.save(out_p)
                        _write_json(os.path.join(out_dir, f"{stem}_i2i.json"), {"stem": stem, "prompt": prompt, "output": out_p})
                    else:
                        raise RuntimeError(f"No generated image for {tag}: {stem}")

            if args.shard_id == 0 and not args.inference_only:
                if args.eval_fid and not args.skip_fid:
                    _eval_fid(out_dir, os.path.join(args.gt_root, gt_subdir), args.metric_batch, metrics_dir, summary, tag, args.inception_local)
                if args.eval_kid:
                    _eval_kid(out_dir, os.path.join(args.gt_root, gt_subdir), args.metric_batch, metrics_dir, summary, tag, args.kid_subset_size, args.inception_local)
                if args.eval_lpips:
                    _eval_lpips(out_dir, os.path.join(args.gt_root, gt_subdir), args.metric_batch, metrics_dir, summary, tag, args.lpips_net, args.lpips_root)
                if args.eval_clip:
                    _eval_clipscore(out_dir, args.clip_local, args.metric_batch, metrics_dir, summary, tag)

                if args.eval_paired:
                    _eval_paired(out_dir, os.path.join(args.gt_root, gt_subdir), args.metric_batch, metrics_dir, summary, tag, args.dino_local, args.vgg_local)

    _run_gen_task(infer_dseg, "gt_rgb_dseg_text2rgb", out_dseg, "dseg_text2rgb", True)
    _run_gen_task(infer_seg, "gt_rgb_seg_text2rgb", out_seg, "seg_text2rgb", False)
    _run_gen_task(infer_d, "gt_rgb_d_text2rgb", out_d, "d_text2rgb", False)

    if args.shard_id == 0:
        _write_json(os.path.join(metrics_dir, "summary.json"), summary)
    _teardown()

if __name__ == "__main__":
    main()
