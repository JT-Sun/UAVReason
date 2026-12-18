"""Score fixed 80 m prompt and 120 m sensitivity, with no GT fitting."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image

def measures(pred, gt, clip):
    if not len(gt):
        return dict(n_pixels=0)
    err = pred - gt
    sq = float(np.dot(err, err))
    ratio = np.maximum(pred / gt, gt / np.maximum(pred, 1e-8))
    return dict(
        n_pixels=len(gt), absrel=float(np.mean(np.abs(err) / gt)),
        sq_error_sum_m2=sq, rmse_m=float(np.sqrt(sq / len(gt))),
        delta1=float(np.mean(ratio < 1.25)),
        gt_at_or_above_clip=float(np.mean(gt >= clip)),
        pred_at_clip=float(np.mean(pred >= clip - .5 * clip / 255)),
    )

def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok":
            continue
        for seq in (row["sequence"], "ALL"):
            groups[row["model"], row["target"], row["clip_m"], seq].append(row)
    out = []
    for (model, target, clip, seq), group in sorted(groups.items()):
        n = sum(r["n_pixels"] for r in group)
        fields = ("absrel", "delta1", "gt_at_or_above_clip", "pred_at_clip")
        summary = {key: sum(r[key] * r["n_pixels"] for r in group) / n for key in fields}
        out.append(dict(model=model, target=target, clip_m=clip, sequence=seq, n_frames=len(group),
                        n_pixels=n, rmse_m=float(np.sqrt(sum(r["sq_error_sum_m2"] for r in group) / n)),
                        **summary))
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("models", nargs="+")
    a = p.parse_args()
    cache = a.cache or a.root / "predictions"
    a.output.mkdir(parents=True, exist_ok=False)
    manifest_file = a.manifest or a.root / "depth200_ids.jsonl"
    manifest = [json.loads(line) for line in manifest_file.open()]
    rows = []
    for item in manifest:
        key = item["id"]
        with np.load(a.root / "lidar" / "sparse_depth" / (key + ".npz"), allow_pickle=False) as lidar:
            uv, z, shape = lidar["uv"], lidar["z"], lidar["shape"]
        h, w = shape
        dense = np.load(item["gt"], allow_pickle=False).squeeze()
        assert dense.shape == (h, w)
        valid = np.isfinite(dense) & (dense > 0)
        for model in a.models:
            path = cache / model / (key + ".png")
            row = dict(id=key, sequence=item["sequence"], model=model, prediction=str(path))
            if not path.is_file():
                if not a.allow_partial:
                    raise FileNotFoundError(path)
                rows.append(dict(row, status="missing"))
                continue
            with Image.open(path) as image:
                normalized = 1 - np.asarray(image.convert("L"), dtype=np.float32) / 255
            resized = np.asarray(Image.fromarray(normalized).resize((int(w), int(h)), Image.Resampling.BILINEAR))
            values = [("released_dense_axial", resized[valid], dense[valid]),
                      ("synchronized_lidar_axial", resized[uv[:, 1], uv[:, 0]], z)]
            for target, pred, gt in values:
                for clip in (80, 120):
                    rows.append(dict(row, status="ok", target=target, clip_m=clip, **measures(pred * clip, gt, clip)))
    with (a.output / "scores.jsonl").open("w") as fp:
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(rows)
    if summary:
        with (a.output / "table.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    (a.output / "metrics.json").write_text(json.dumps({
        "requested_frames": len(manifest), "models": a.models,
        "missing": sum(r["status"] == "missing" for r in rows),
        "primary_clip_m": 80, "sensitivity_clip_m": 120,
        "summary": summary,
    }, indent=2) + "\n")

if __name__ == "__main__":
    main()
