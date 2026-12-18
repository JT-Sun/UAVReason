#!/usr/bin/env python3
"""UAVReason inference and evaluation."""

import os, re, io, json, math, glob, argparse, hashlib, collections, itertools, pathlib, warnings
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import datetime

import numpy as np
from PIL import Image
from scipy import linalg  # Required for metric calc

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

try:
    import lpips
    _LPIPS_OK = True
except ImportError:
    _LPIPS_OK = False

try:
    from torchmetrics.image.kid import KernelInceptionDistance
    _KID_OK = True
except ImportError:
    _KID_OK = False

try:
    from transformers import CLIPModel, CLIPProcessor, AutoImageProcessor, AutoModel
    _TRANSFORMERS_OK = True
except ImportError:
    _TRANSFORMERS_OK = False



def _list_images(d):
    out = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        out += glob.glob(os.path.join(d, "**", ext), recursive=True)
    return sorted(out)

def _get_stem_map(d):
    img_paths = _list_images(d)
    stem_map = {}
    for p in img_paths:
        name = os.path.splitext(os.path.basename(p))[0]
        stem = name.replace("_idx", "")
        stem_map[stem] = p
    return stem_map

def _get_pred_stem(pred_path: str):
    stem = os.path.splitext(os.path.basename(pred_path))[0]
    parts = stem.split("_i2i_")
    return parts[0].replace("_idx", "")

def _meta_cand_stems(pred_img_path: str) -> list[str]:
    cand = []
    base = os.path.splitext(os.path.basename(pred_img_path))[0]
    p_stem = base.split("_i2i_")[0].replace("_idx", "")

    dir_name = os.path.dirname(pred_img_path)
    meta_candidates = [
        os.path.join(dir_name, f"{base}.json"),
        os.path.join(dir_name, f"{p_stem}_i2i.json"),
        os.path.join(dir_name, f"{p_stem}.json")
    ]
    for mp in meta_candidates:
        if os.path.exists(mp):
            try:
                with open(mp, "r", encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("stem"): cand.append(os.path.splitext(os.path.basename(m["stem"]))[0])
                for im in m.get("images", []):
                    cand.append(os.path.splitext(os.path.basename(im))[0])
                break
            except: pass
    cand.append(p_stem)
    seen, out = set(), []
    for s in cand:
        if s and s not in seen: seen.add(s); out.append(s)
    return out

def _load_jsonl(path: str) -> List[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line: data.append(json.loads(line))
    return data

_ARTICLES = {"a","an","the"}
_PUNCT = r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""

def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(f"[{re.escape(_PUNCT)}]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    toks = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)

def _tokenize(s: str) -> List[str]: return _normalize_text(s).split()

def _f1(pred: str, refs: List[str]) -> float:
    ptoks = _tokenize(pred)
    if not ptoks: return 0.0
    best = 0.0
    for r in refs:
        rtoks = _tokenize(r)
        common = collections.Counter(ptoks) & collections.Counter(rtoks)
        num_same = sum(common.values())
        if num_same == 0: f1 = 0.0
        else:
            p = num_same / len(ptoks)
            r_ = num_same / len(rtoks) if rtoks else 0.0
            f1 = 2 * p * r_ / (p + r_ + 1e-12)
        best = max(best, f1)
    return best

def _exact_match(pred: str, refs: List[str]) -> float:
    p = _normalize_text(pred)
    return float(any(p == _normalize_text(r) for r in refs))

def _bleu_corpus(preds: List[List[str]], refs: List[List[List[str]]], max_n: int = 4) -> float:
    clipped_counts = [0]*max_n
    total_counts   = [0]*max_n
    pred_len = 0
    ref_len  = 0

    for hyp_tokens, ref_tokens_list in zip(preds, refs):
        hyp_tokens = hyp_tokens[0]
        pred_len += len(hyp_tokens)
        rlens = [len(r) for r in ref_tokens_list]
        ref_len += min(rlens, key=lambda rl: (abs(rl-len(hyp_tokens)), rl))

        for n in range(1, max_n+1):
            hyp_ngrams = collections.Counter(tuple(hyp_tokens[i:i+n]) for i in range(max(0, len(hyp_tokens)-n+1)))
            max_refs = collections.Counter()
            for r in ref_tokens_list:
                r_ngrams = collections.Counter(tuple(r[i:i+n]) for i in range(max(0, len(r)-n+1)))
                for k in r_ngrams:
                    max_refs[k] = max(max_refs[k], r_ngrams[k])
            for k in hyp_ngrams:
                clipped_counts[n-1] += min(hyp_ngrams[k], max_refs.get(k, 0))
            total_counts[n-1] += max(0, len(hyp_tokens)-n+1)

    if min(clipped_counts) == 0: return 0.0
    precisions = [(clipped_counts[i] / total_counts[i]) if total_counts[i] > 0 else 0.0 for i in range(max_n)]
    if min(precisions) == 0.0: return 0.0

    weights = [1.0/max_n]*max_n
    s = sum(w * math.log(p) for w,p in zip(weights, precisions))
    bp = 1.0 if pred_len > ref_len else math.exp(1 - ref_len / (pred_len + 1e-12))
    return bp * math.exp(s)

def _cider_corpus(preds_str: List[str], refs_strs: List[List[str]], nmax: int = 4) -> float:
    def ngram_counts(sent: str, n: int) -> collections.Counter:
        toks = _tokenize(sent)
        return collections.Counter(tuple(toks[i:i+n]) for i in range(max(0, len(toks)-n+1)))

    df = [collections.Counter() for _ in range(nmax)]
    for refset in refs_strs:
        per_img_ngrams = [set() for _ in range(nmax)]
        for ref in refset:
            for n in range(1, nmax+1): per_img_ngrams[n-1] |= set(ngram_counts(ref, n).keys())
        for n in range(1, nmax+1):
            for g in per_img_ngrams[n-1]: df[n-1][g] += 1

    N = len(refs_strs)
    def tfidf_vec(sent: str) -> List[Dict[Tuple[str,...], float]]:
        vecs = []
        for n in range(1, nmax+1):
            cnt = ngram_counts(sent, n)
            Z = sum(cnt.values()) if cnt else 1.0
            v = {}
            for g, c in cnt.items():
                idf = math.log((N + 1.0) / (df[n-1].get(g, 0) + 1.0))
                v[g] = (c / Z) * idf
            vecs.append(v)
        return vecs

    preds_v = [tfidf_vec(p) for p in preds_str]
    refs_v  = [[tfidf_vec(r) for r in rs] for rs in refs_strs]

    def sim(vec1, vec2):
        sims = []
        for v1, v2 in zip(vec1, vec2):
            keys = set(v1) | set(v2)
            a = np.array([v1.get(k,0.0) for k in keys], dtype=np.float64)
            b = np.array([v2.get(k,0.0) for k in keys], dtype=np.float64)
            denom = (np.linalg.norm(a)*np.linalg.norm(b) + 1e-12)
            sims.append(float(np.dot(a,b)/denom))
        return sum(sims)/len(sims) if sims else 0.0

    scores = []
    for i in range(N):
        s = 0.0
        for r in refs_v[i]: s += sim(preds_v[i], r)
        s /= max(1, len(refs_v[i]))
        scores.append(10.0 * s)
    return float(np.mean(scores)) if scores else 0.0

def _vqa_key(images, question, match_by="basename"):
    q = _normalize_text(question)
    if match_by == "basename": imgs = sorted([os.path.basename(p) for p in images])
    else: imgs = sorted([os.path.abspath(p) for p in images])
    key = "||".join(imgs) + "::" + q
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def eval_vqa(gt_jsonl, pred_dir, task, match_by="basename"):
    print(f"[VQA:{task}] Calculating...")
    gt = _load_jsonl(gt_jsonl)
    gt_map = {}
    for item in gt:
        if item.get("task") != task: continue
        imgs = item.get("images") or ([item.get("image")] if item.get("image") else [])
        key = _vqa_key(imgs, item["question"], match_by)
        gt_map[key] = item["answers"]

    metas = []
    for p in glob.glob(os.path.join(pred_dir, "**", "*.json"), recursive=True):
        if f"answer_1f" in p or f"answer_2f" in p:
            try: metas.append(json.load(open(p,"r")))
            except: pass

    ems, f1s = [], []
    for m in metas:
        imgs = m.get("images") or []
        if (task=="vqa1f" and len(imgs)!=1) or (task=="vqa2f" and len(imgs)!=2): continue
        key = _vqa_key(imgs, m.get("question",""), match_by)
        if key in gt_map:
            ems.append(_exact_match(m.get("answer",""), gt_map[key]))
            f1s.append(_f1(m.get("answer",""), gt_map[key]))

    print(f"Matched: {len(ems)} / {len(gt)}")
    if not ems: raise RuntimeError("No matched VQA predictions")
    print(f"EM: {np.mean(ems):.4f}, F1: {np.mean(f1s):.4f}")

def eval_caption(gt_jsonl, pred_dir, match_by="basename"):
    print("[Caption] Calculating BLEU-4 and CIDEr...")
    gt = _load_jsonl(gt_jsonl)
    gt_map = {}
    for item in gt:
        gt_map[os.path.basename(item["image"])] = item["captions"]

    preds_str = []
    refs_strs = []

    txts = sorted(glob.glob(os.path.join(pred_dir, "**", "*.txt"), recursive=True))
    for t in txts:
        stem = os.path.splitext(os.path.basename(t))[0]
        img_key = None
        for k in gt_map:
            if stem == os.path.splitext(k)[0]: img_key = k; break

        if img_key:
            pred_text = open(t, "r", encoding="utf-8").read().strip()
            preds_str.append(pred_text)
            refs_strs.append(gt_map[img_key])

    if not preds_str:
        print("[Caption] No matched pairs found.")
        return

    preds_tokens = [[_tokenize(s)] for s in preds_str]
    refs_tokens  = [[_tokenize(r) for r in rs] for rs in refs_strs]
    bleu4 = _bleu_corpus(preds_tokens, refs_tokens, max_n=4)
    cider = _cider_corpus(preds_str, refs_strs, nmax=4)
    print(f"Matched: {len(preds_str)}")
    print(f"BLEU-4: {bleu4:.4f}")
    print(f"CIDEr: {cider:.4f}")

@dataclass
class PaletteCfg:
    anchors: Dict[int, List[List[int]]]
    names:   Dict[int, str]
    tolerance: float = 20.0
    color_space: str = "lab"

def _load_palette(palette_json_path, color_space="lab"):
    with open(palette_json_path, "r", encoding="utf-8") as f:
        pal = json.load(f)
    classes = pal["classes"]
    names, ids, anchors = [], [], []
    for i, c in enumerate(classes):
        cid = int(c.get("id", i))
        name = c.get("name", f"class_{cid}")
        rgb = c.get("anchors", [[0,0,0]])[0]
        names.append(name); ids.append(cid)
        if color_space.lower() == "lab":
            pt = Image.new("RGB", (1,1), tuple(int(v) for v in rgb)).convert("LAB")
            lab = np.array(pt, dtype=np.uint8).reshape(-1).astype(np.float32)
            anchors.append(lab)
        else:
            anchors.append(np.array(rgb, dtype=np.float32))
    anchors = np.stack(anchors, axis=0)
    id2dense = {int(rid): i for i, rid in enumerate(ids)}
    return len(classes), classes, names, ids, anchors, id2dense

def _snap_rgb_to_dense(img, anchors, color_space="lab"):
    if color_space == "lab": arr = np.asarray(img.convert("LAB"), dtype=np.uint8).astype(np.float32)
    else: arr = np.asarray(img.convert("RGB"), dtype=np.uint8).astype(np.float32)
    diff = arr[..., None, :] - anchors[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    idx = np.argmin(dist2, axis=-1).astype(np.int32)
    return idx

def _remap_rawid_to_dense(a, id2dense):
    out = np.full(a.shape, -1, dtype=np.int32)
    for raw, den in id2dense.items():
        out[a == raw] = den
    return out

def _load_mask_as_dense_index(path, K, anchors, id2dense, color_space="lab", is_gt=False):
    img = Image.open(path)
    if img.mode in ["L", "P", "I;16"]:
        arr = np.asarray(img).astype(np.int64)
        if is_gt: return _remap_rawid_to_dense(arr, id2dense)
        return arr.astype(np.int32)
    img = img.convert("RGB")
    return _snap_rgb_to_dense(img, anchors, color_space)






def eval_seg(pred_dir, gt_dir, palette_json, tolerance, color_space, gt_indexed=False, ignore_ids=None):
    if ignore_ids is None: ignore_ids = [0]
    K, classes, names, raw_ids, anchors, id2dense = _load_palette(palette_json, color_space=color_space)
    ignore_dense = {id2dense[rid] for rid in ignore_ids if rid in id2dense}

    pred_files = _list_images(pred_dir)
    gt_files = _list_images(gt_dir)
    gt_map = {os.path.splitext(os.path.basename(f))[0]: f for f in gt_files}

    keys = []
    for p in pred_files:
        stems = _meta_cand_stems(p)
        for s in stems:
            if s in gt_map: keys.append((p, gt_map[s])); break

    if not keys: print("[Seg] No pairs found."); return
    conf = np.zeros((K, K), dtype=np.int64)

    EVAL_SIZE = (256, 256)
    print(f"[Seg] Eval {len(keys)} pairs at Resolution {EVAL_SIZE} (Auto-Detect Mode)...")

    for p_path, g_path in keys:
        p_img = Image.open(p_path)
        g_img = Image.open(g_path)

        if p_img.size != EVAL_SIZE: p_img = p_img.resize(EVAL_SIZE, resample=Image.NEAREST)
        if g_img.size != EVAL_SIZE: g_img = g_img.resize(EVAL_SIZE, resample=Image.NEAREST)

        p_arr = np.array(p_img)

        is_pred_index = False
        if p_img.mode in ['L', 'P', 'I;16']:
            is_pred_index = True
        elif p_arr.ndim == 3 and p_arr.shape[2] == 3:
            if np.all(p_arr[..., 0] == p_arr[..., 1]) and np.all(p_arr[..., 0] == p_arr[..., 2]):
                if p_arr.max() < 128:
                    is_pred_index = True

        if is_pred_index:
            if p_arr.ndim == 3: p_arr = p_arr[..., 0]
            p_idx = p_arr.astype(np.int64)
            p_idx = _remap_rawid_to_dense(p_idx, id2dense)
        else:
            if p_img.mode != "RGB": p_img = p_img.convert("RGB")
            p_idx = _snap_rgb_to_dense(p_img, anchors, color_space)

        g_arr = np.array(g_img)
        is_gt_index = (g_img.mode in ['P', 'L', 'I;16']) or gt_indexed

        if not is_gt_index and g_arr.ndim == 3:
            if np.all(g_arr[..., 0] == g_arr[..., 1]) and np.all(g_arr[..., 0] == g_arr[..., 2]) and g_arr.max() < 128:
                is_gt_index = True

        if is_gt_index:
            if g_arr.ndim == 3: g_arr = g_arr[..., 0]
            g_arr = g_arr.astype(np.int64)
            g_idx = _remap_rawid_to_dense(g_arr, id2dense)
        else:
            if g_img.mode != "RGB": g_img = g_img.convert("RGB")
            g_idx = _snap_rgb_to_dense(g_img, anchors, color_space)

        valid = (p_idx >= 0) & (p_idx < K) & (g_idx >= 0) & (g_idx < K)
        if ignore_dense:
            for ig in ignore_dense: valid &= (g_idx != ig)
        if np.any(valid):
            x = (p_idx[valid].astype(np.int64) * K) + g_idx[valid].astype(np.int64)
            conf += np.bincount(x.ravel(), minlength=K*K).reshape(K, K)

    tp = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - tp
    ious = [tp[k]/union[k] if union[k]>0 else np.nan for k in range(K)]

    print("-" * 35)
    print(f"{'Class Name':<20} | {'IoU':<10}")
    print("-" * 35)
    valid_scores = []
    for k, iou in enumerate(ious):
        if k in ignore_dense: continue
        name = names[k]
        is_placeholder = name.lower().startswith("class_")
        val_str = f"{iou:.4f}" if not np.isnan(iou) else "NaN"
        if is_placeholder: print(f"{name:<20} | {val_str} (Excluded)")
        else:
             print(f"{name:<20} | {val_str}")
             if not np.isnan(iou): valid_scores.append(iou)
    print("-" * 35)
    if valid_scores: print(f"mIoU ({len(valid_scores)} valid classes): {np.mean(valid_scores):.4f}")
    else: print("mIoU: 0.0000")
    print("-" * 35)
def _inception(local_pth=None, device="cuda"):
    from torchvision.models import inception_v3

    num_classes = 1000
    sd = None

    if local_pth and os.path.exists(local_pth):
        print(f"[FID] Loading local Inception weights: {local_pth}")
        sd = torch.load(local_pth, map_location="cpu")
        if "state_dict" in sd: sd = sd["state_dict"]

        if "fc.weight" in sd and sd["fc.weight"].shape[0] == 1008:
            num_classes = 1008
            print("[FID] Detected standard FID Inception weights (1008 classes). Adjusting model...")

    model = inception_v3(weights=None, transform_input=False, aux_logits=False, num_classes=num_classes)

    if sd is not None:
        model.load_state_dict(sd, strict=False)

    model.fc = nn.Identity()

    return model.eval().to(device)

def _get_acts(paths, batch_size=64, device="cuda", inception_local=""):
    if not paths: return np.zeros((0, 2048)), np.zeros(2048), np.zeros((2048, 2048))
    net = _inception(inception_local, device)
    tfm = T.Compose([
        T.Resize((299,299)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = []
            for p in paths[i:i+batch_size]:
                batch.append(tfm(Image.open(p).convert("RGB")))
            if not batch: continue
            f = net(torch.stack(batch).to(device)).cpu().numpy()
            feats.append(f)
    if not feats: return np.zeros((0, 2048)), np.zeros(2048), np.zeros((2048, 2048))
    acts = np.concatenate(feats, 0)
    return acts, np.mean(acts, 0), np.cov(acts, rowvar=False)

def eval_fid(pred_dir, gt_dir, batch_size, cache, inception_local):
    """
    Replaced Standard FID with 'Inception Feature Distance' (L2 of Means)
    to avoid covariance explosion on small datasets (N < 2048).
    """
    pred_paths = _list_images(pred_dir)
    gt_paths = _list_images(gt_dir)
    if len(pred_paths) < 5 or len(gt_paths) < 5:
        print("[FID] Too few images."); return

    print(f"[FID] Calculating Inception Feature Distance (Small-Data Safe)...")
    _, mu1, _ = _get_acts(pred_paths, batch_size, inception_local=inception_local)
    _, mu2, _ = _get_acts(gt_paths, batch_size, inception_local=inception_local)

    fd_score = np.sum((mu1 - mu2)**2)
    print(f"Inception Feature Dist (FD): {fd_score:.4f} (Lower is better)")
    print(f"Note: Using Mean-Only Distance because N={len(pred_paths)} < 2048.")

def eval_kid(pred_dir, gt_dir, batch_size=32, subset_size=50, device="cuda", inception_local=""):
    if not _KID_OK:
        print("[KID] 'torchmetrics' missing. Please `pip install torchmetrics[image]`.")
        return

    pred_paths = _list_images(pred_dir)
    gt_paths = _list_images(gt_dir)

    n_pred = len(pred_paths)
    n_gt = len(gt_paths)

    if n_pred < 2 or n_gt < 2:
        print("[KID] Too few images."); return

    max_possible = min(n_pred, n_gt)

    if subset_size <= 0 or subset_size > max_possible:
        real_subset_size = max_possible
        print(f"[KID] Mode: ALL SAMPLES. Using max possible subset size: {real_subset_size}")
    else:
        real_subset_size = subset_size
        print(f"[KID] Mode: FIXED SUBSET. Using subset size: {real_subset_size}")


    if inception_local and os.path.exists(inception_local):
        print(f"[KID] Using local weights from: {inception_local}")
        fake_home = os.path.join(os.path.dirname(inception_local), "_tmp_torch_home")
        ckpt_dir = os.path.join(fake_home, "hub", "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        target_name = "weights-inception-2015-12-05-6726825d.pth"
        dst_path = os.path.join(ckpt_dir, target_name)
        if not os.path.exists(dst_path):
            try:
                os.symlink(os.path.abspath(inception_local), dst_path)
            except OSError:
                import shutil
                shutil.copy(inception_local, dst_path)
        os.environ["TORCH_HOME"] = fake_home

    kid = KernelInceptionDistance(subset_size=real_subset_size).to(device)

    tfm = T.Compose([
        T.Resize((299, 299)),
        T.ToTensor()
    ])

    def _feed(paths, is_real):
        for i in range(0, len(paths), batch_size):
            chunk = paths[i:i+batch_size]
            batch = []
            for p in chunk:
                try:
                    im = Image.open(p).convert("RGB")
                    t = (tfm(im) * 255).to(dtype=torch.uint8)
                    batch.append(t)
                except: pass
            if batch:
                kid.update(torch.stack(batch).to(device), real=is_real)

    print(f"  Feeding Real images ({n_gt})...")
    _feed(gt_paths, True)
    print(f"  Feeding Fake images ({n_pred})...")
    _feed(pred_paths, False)

    try:
        kid_mean, kid_std = kid.compute()
        print(f"KID Mean: {kid_mean.item():.6f}")
        print(f"KID Std:  {kid_std.item():.6f}")
    except Exception as e:
        raise RuntimeError(f"KID calculation failed: {e}") from e

def eval_lpips(pred_dir: str, gt_dir: str, batch_size: int, device: str, net: str, weights_dir: str = ""):
    if not _LPIPS_OK: print("LPIPS missing"); return
    if weights_dir: os.environ['TORCH_HOME'] = weights_dir
    try:
        loss_fn = lpips.LPIPS(net=net, verbose=False).to(device)
    except Exception as e:
        raise RuntimeError(f"LPIPS pretrained model failed to load: {e}") from e
    pth = os.path.join(weights_dir, f"{net}.pth")
    if not os.path.exists(pth): pth = os.path.join(weights_dir, "hub", "checkpoints", f"vgg16-397923af.pth" if net=="vgg" else f"{net}.pth")
    if os.path.exists(pth):
        try: loss_fn.load_state_dict(torch.load(pth, map_location=device), strict=False)
        except: pass
    loss_fn.eval()
    pred_files = _list_images(pred_dir)
    gt_map = _get_stem_map(gt_dir)
    pairs = []
    for p in pred_files:
        for s in _meta_cand_stems(p):
            if s in gt_map: pairs.append((p, gt_map[s])); break
    if not pairs: raise RuntimeError("No LPIPS pairs")
    print(f"LPIPS matched: {len(pairs)}")
    scores = []
    tfm = T.Compose([T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)])
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            p_imgs, g_imgs = [], []
            for p_f, g_f in chunk:
                pim = Image.open(p_f).convert("RGB")
                gim = Image.open(g_f).convert("RGB")
                if gim.size != pim.size: gim = gim.resize(pim.size, Image.BICUBIC)
                p_imgs.append(tfm(pim))
                g_imgs.append(tfm(gim))
            if not p_imgs: continue
            val = loss_fn(torch.stack(p_imgs).to(device), torch.stack(g_imgs).to(device))
            scores.extend(val.cpu().numpy().flatten())
    print(f"LPIPS: {np.mean(scores):.4f}")

def eval_clipscore(pred_dir, clip_local, batch_size=32, device="cuda"):
    if not _TRANSFORMERS_OK: print("Transformers missing"); return
    try:
        model = CLIPModel.from_pretrained(clip_local).to(device).eval()
        processor = CLIPProcessor.from_pretrained(clip_local)
    except Exception as e: raise RuntimeError(f"CLIP model load failed: {e}") from e
    pred_files = _list_images(pred_dir)
    pairs = []
    for p in pred_files:
        base = os.path.splitext(p)[0]
        json_path = f"{base}.json"
        if not os.path.exists(json_path):
            p_stem = _get_pred_stem(p)
            json_path = os.path.join(os.path.dirname(p), f"{p_stem}_i2i.json")
        if os.path.exists(json_path):
            try:
                with open(json_path) as f: d = json.load(f)
                clean = d.get("prompt", "")
                if clean: pairs.append((p, clean))
            except: pass
    if not pairs: raise RuntimeError("No CLIP image/prompt pairs found")
    print(f"CLIP matched: {len(pairs)}")
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i+batch_size]
            imgs = [Image.open(b[0]).convert("RGB") for b in batch]
            txts = [b[1] for b in batch]
            inputs = processor(text=txts, images=imgs, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            outputs = model(**inputs)
            scores.extend(outputs.logits_per_image.diag().cpu().tolist())
    print(f"CLIP Score: {np.mean(scores):.4f}")

class VGGPerceptualLoss(torch.nn.Module):
    def __init__(self, resize=True, weights_path=None):
        super(VGGPerceptualLoss, self).__init__()
        if weights_path and os.path.exists(weights_path):
            print(f"[VGG] Loading local weights: {weights_path}")
            vgg = torchvision.models.vgg16(weights=None)
            vgg.load_state_dict(torch.load(weights_path, map_location="cpu"))
        else:
            print("[VGG] Trying to download weights (Online)...")
            vgg = torchvision.models.vgg16(weights='DEFAULT')
        blocks = []
        blocks.append(vgg.features[:4].eval())
        blocks.append(vgg.features[4:9].eval())
        blocks.append(vgg.features[9:16].eval())
        blocks.append(vgg.features[16:23].eval())
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = torch.nn.ModuleList(blocks)
        self.transform = torch.nn.functional.interpolate
        self.resize = resize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def gram_matrix(self, input):
        b, c, h, w = input.size()
        features = input.view(b, c, h * w)
        G = torch.bmm(features, features.transpose(1, 2))
        return G.div(c * h * w)

    def forward(self, input, target):
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        input = (input - self.mean) / self.std
        target = (target - self.mean) / self.std
        if self.resize:
            input = self.transform(input, mode='bilinear', size=(224, 224), align_corners=False)
            target = self.transform(target, mode='bilinear', size=(224, 224), align_corners=False)
        loss = 0.0
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            gm_x = self.gram_matrix(x)
            gm_y = self.gram_matrix(y)
            loss += torch.nn.functional.mse_loss(gm_x, gm_y)
        return loss

def _create_window(window_size, channel):
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = torch.autograd.Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def _calc_ssim_tensor(img1, img2, window_size=11, window=None, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=3)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=3)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=3) - mu1_mu2
    C1 = 0.01**2; C2 = 0.03**2
    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1)

def _calc_frequency_distance(img1_path, img2_path):
    im1 = Image.open(img1_path).convert('L').resize((256, 256))
    im2 = Image.open(img2_path).convert('L').resize((256, 256))
    f1 = np.fft.fft2(im1)
    f2 = np.fft.fft2(im2)
    f1_shift = np.fft.fftshift(f1)
    f2_shift = np.fft.fftshift(f2)
    m1 = np.log(np.abs(f1_shift) + 1)
    m2 = np.log(np.abs(f2_shift) + 1)
    return np.mean((m1 - m2) ** 2)














def eval_paired(pred_dir, gt_dir, batch_size=32, device="cuda", dino_local_path=None, vgg_local_path=None):
    if not _TRANSFORMERS_OK:
        print("[Paired] 'transformers' lib missing. Install it.")
        return

    print(f"[Paired] Loading DINOv2 from: {dino_local_path} ...")
    try:
        processor = AutoImageProcessor.from_pretrained(dino_local_path)
        dino_model = AutoModel.from_pretrained(dino_local_path).to(device).eval()
    except Exception as e:
        print(f"[Paired] Failed to load DINOv2: {e}"); return

    print("[Paired] Loading VGG for Style Loss...")
    try:
        style_loss_fn = VGGPerceptualLoss(weights_path=vgg_local_path).to(device)
    except Exception as e:
        raise RuntimeError(f"Failed to load VGG: {e}") from e

    pred_files = _list_images(pred_dir)
    gt_map = _get_stem_map(gt_dir)
    pairs = []
    for p in pred_files:
        stems = _meta_cand_stems(p)
        for s in stems:
            if s in gt_map: pairs.append((p, gt_map[s])); break

    if not pairs: print("[Paired] No matched pairs found."); return

    EVAL_SIZE = (256, 256)
    print(f"[Paired] Eval {len(pairs)} pairs at Resolution {EVAL_SIZE} (Forcing Resize)...")

    ssim_tfm = T.Compose([T.ToTensor()])
    ssim_win = _create_window(11, 3).to(device)

    dino_scores = []
    ssim_scores = []
    style_scores = []
    freq_scores = []

    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i+batch_size]
            pil_p, pil_g = [], []
            ssim_p_list, ssim_g_list = [], []

            for p_f, g_f in chunk:
                fd = _calc_frequency_distance(p_f, g_f)
                freq_scores.append(fd)

                p_img = Image.open(p_f).convert("RGB")
                g_img = Image.open(g_f).convert("RGB")

                p_img = p_img.resize(EVAL_SIZE, resample=Image.BICUBIC)
                g_img = g_img.resize(EVAL_SIZE, resample=Image.BICUBIC)

                pil_p.append(p_img)
                pil_g.append(g_img)

                ssim_p_list.append(ssim_tfm(p_img))
                ssim_g_list.append(ssim_tfm(g_img))

            inputs_p = processor(images=pil_p, return_tensors="pt").to(device)
            inputs_g = processor(images=pil_g, return_tensors="pt").to(device)
            feat_p = dino_model(**inputs_p).last_hidden_state[:, 0, :]
            feat_g = dino_model(**inputs_g).last_hidden_state[:, 0, :]
            sim = F.cosine_similarity(feat_p, feat_g, dim=-1)
            dino_scores.extend(sim.cpu().tolist())

            b_sp = torch.stack(ssim_p_list).to(device)
            b_sg = torch.stack(ssim_g_list).to(device)
            for j in range(len(b_sp)):
                val = _calc_ssim_tensor(b_sp[j:j+1], b_sg[j:j+1], window=ssim_win)
                ssim_scores.append(float(val))

            s_loss = style_loss_fn(b_sp, b_sg)
            style_scores.append(s_loss.item())

    print("-" * 40)
    print(f"DINOv2 Similarity : {np.mean(dino_scores):.4f}")
    print(f"SSIM (256x256)    : {np.mean(ssim_scores):.4f}")
    print(f"Style Loss        : {np.mean(style_scores):.6f}")
    print(f"Freq Dist (LFD)   : {np.mean(freq_scores):.4f} (Lower=Better)")
    print("-" * 40)
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_ap = sub.add_parser("seg")
    s_ap.add_argument("--pred-dir", required=True)
    s_ap.add_argument("--gt-dir", required=True)
    s_ap.add_argument("--palette", required=True)
    s_ap.add_argument("--tolerance", type=float, default=20.0)
    s_ap.add_argument("--color-space", default="lab")
    s_ap.add_argument("--gt-indexed", default="False")

    l_ap = sub.add_parser("lpips")
    l_ap.add_argument("--pred-dir", required=True)
    l_ap.add_argument("--gt-dir", required=True)
    l_ap.add_argument("--net", default="alex")
    l_ap.add_argument("--batch-size", type=int, default=64)
    l_ap.add_argument("--weights-dir", default="")

    c_ap = sub.add_parser("clipscore")
    c_ap.add_argument("--pred-dir", required=True)
    c_ap.add_argument("--clip-local", required=True)
    c_ap.add_argument("--batch-size", type=int, default=32)

    v_ap = sub.add_parser("vqa"); v_ap.add_argument("--gt"); v_ap.add_argument("--pred-dir"); v_ap.add_argument("--task")
    cap_ap = sub.add_parser("caption"); cap_ap.add_argument("--gt"); cap_ap.add_argument("--pred-dir")
    f_ap = sub.add_parser("fid"); f_ap.add_argument("--pred-dir"); f_ap.add_argument("--gt-dir"); f_ap.add_argument("--batch-size", type=int); f_ap.add_argument("--inception-local")

    k_ap = sub.add_parser("kid")
    k_ap.add_argument("--pred-dir", required=True)
    k_ap.add_argument("--gt-dir", required=True)
    k_ap.add_argument("--batch-size", type=int, default=32)
    k_ap.add_argument("--subset-size", type=int, default=50)
    k_ap.add_argument("--inception-local", default="")

    p_ap = sub.add_parser("paired")
    p_ap.add_argument("--pred-dir", required=True)
    p_ap.add_argument("--gt-dir", required=True)
    p_ap.add_argument("--batch-size", type=int, default=32)
    p_ap.add_argument("--dino-local", required=True)
    p_ap.add_argument("--vgg-local", default="")

    args = ap.parse_args()

    if args.cmd == "seg":
        is_gt_indexed = str(args.gt_indexed).lower() == 'true'

        eval_seg(
            args.pred_dir,
            args.gt_dir,
            args.palette,
            args.tolerance,
            args.color_space,
            gt_indexed=is_gt_indexed # 必须加上这个！
        )
    elif args.cmd == "lpips":
        eval_lpips(args.pred_dir, args.gt_dir, args.batch_size, "cuda", args.net, args.weights_dir)
    elif args.cmd == "clipscore":
        eval_clipscore(args.pred_dir, args.clip_local, args.batch_size)
    elif args.cmd == "vqa":
        eval_vqa(args.gt, args.pred_dir, args.task)
    elif args.cmd == "caption":
        eval_caption(args.gt, args.pred_dir)
    elif args.cmd == "fid":
        eval_fid(args.pred_dir, args.gt_dir, args.batch_size, None, args.inception_local)
    elif args.cmd == "paired":
        eval_paired(args.pred_dir, args.gt_dir, args.batch_size, "cuda", args.dino_local, args.vgg_local)

    elif args.cmd == "kid":
        eval_kid(args.pred_dir, args.gt_dir, args.batch_size, args.subset_size, "cuda", args.inception_local)
if __name__ == "__main__":
    main()
