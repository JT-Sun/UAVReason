# Run UAVReason with BAGEL

Use the [dataset and model downloads](../README.md#datasets-and-model) and follow the [BAGEL setup guide](https://github.com/bytedance-seed/BAGEL). The reference environment uses [BAGEL revision `a2fa77dd`](https://github.com/ByteDance-Seed/Bagel/commit/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f), Python 3.10, PyTorch 2.5.1 with CUDA 12.1, and Transformers 4.49 for inference.

## 1. Prepare the data

Set `BAGEL_ROOT` to the BAGEL checkout, `BAGEL_MODEL_DIR` to the base weights, and `ANNOTATIONS` to the downloaded UAVReason annotation directory. Under `DATA_ROOT`, place the RGB frames and masks in `UAVScenes/` and the depth sequences in `UAVReason_depth/`. Keep the supplied train/test files and use fresh output directories.

```bash
python -m pip install -r requirements-uavreason.txt

export PREPARED="$PWD/prepared"
export EVAL_INPUT="$PWD/eval_input"

python training/prepare.py \
  --data-root "$DATA_ROOT" --annotations "$ANNOTATIONS" --output "$PREPARED"
python evaluation/prepare.py --prepared "$PREPARED" --output "$EVAL_INPUT"
```

The generated Parquet references the original images by path. The supplied test split holds out complete flights within shared geographic regions.

## 2. Fine-tune

```bash
export RUN_DIR="$PWD/run_joint"
bash training/launch.sh "$BAGEL_ROOT" "$BAGEL_MODEL_DIR" "$PREPARED" "$RUN_DIR" 8
```

This quick-start recipe runs for 10,000 steps with 500 warmup steps and saves every 1,000 steps. The [paper's training schedule](https://arxiv.org/html/2604.05377v2) specifies 30,000 steps, 1,000 warmup steps, and an 11,520-token packing limit. The [dataset configuration](../training/configs/joint_256.yaml) defines the task mixture and image transforms.

## 3. Evaluate

Set `CHECKPOINT` to the fine-tuned `model.safetensors`. Use a fresh prediction directory for each checkpoint.

```bash
export PYTHONPATH="$BAGEL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PREDICTIONS="$PWD/predictions"

CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate.py \
  --model-path "$BAGEL_MODEL_DIR" --checkpoint "$CHECKPOINT" \
  --gt-root "$EVAL_INPUT" --out-root "$PREDICTIONS" \
  --resolution 448 --num-timesteps 20 --dtype bf16 \
  --depth-dmax 80 --depth-near-white --seg-snap --inference-only

CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate.py \
  --model-path "$BAGEL_MODEL_DIR" \
  --gt-root "$EVAL_INPUT" --out-root "$PREDICTIONS" --eval-only --seg-snap
```

Scores are written to `$PREDICTIONS/metrics/summary.json`. The segmentation scorer uses a 256×256 grid. For image-generation metrics, append the relevant flags to the scoring command.

| Metric | Download | Flags |
| --- | --- | --- |
| KID | [Inception v3 weights](https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth) | `--eval-kid --kid-subset-size 1000 --inception-local "$INCEPTION_WEIGHTS"` |
| CLIP | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | `--eval-clip --clip-local "$CLIP_MODEL"` |
| Paired image metrics | [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) · [VGG16 weights](https://download.pytorch.org/models/vgg16-397923af.pth) | `--eval-paired --dino-local "$DINO_MODEL" --vgg-local "$VGG_WEIGHTS"` |

<details>
<summary>Optional semantic judge and LiDAR depth scoring</summary>

**Paper judge.** The main-table LLM-J protocol specifies Qwen3-VL-235B. The [Qwen3-VL-235B-A22B-Instruct model card](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct) provides multi-GPU deployment instructions. Use the published [judge rubric](../evaluation/judge_rubric.py) when applying the paper protocol.

```bash
hf download Qwen/Qwen3-VL-235B-A22B-Instruct --local-dir ./models/Qwen3-VL-235B-A22B-Instruct
```

**Single-GPU judge.** The [local script](../evaluation/judge.py) loads the model on one GPU. The supplementary runs used [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) in a separate Transformers 4.57.1 environment. Set `JUDGE_MODEL` to the downloaded model directory.

The judge manifest needs `id`, `task`, `sequence`, `subtype`, `question`, `images`, and `gt`. Each prediction goes in `$JUDGE_INPUT/$MODEL_LABEL/ID.json` with the same question, images, and reference plus an `answer` field.

```bash
python evaluation/judge.py "$JUDGE_MANIFEST" "$JUDGE_INPUT" "$JUDGE_OUTPUT" \
  "$JUDGE_MODEL" evaluation/judge_rubric.py "$MODEL_LABEL"
```

For depth, use a manifest with `id`, `task: rgb2depth`, `images`, `question`, `sequence`, and `gt` pointing to the dense depth array. Place projected LiDAR arrays at `$LIDAR_ROOT/lidar/sparse_depth/ID.npz` with `uv`, `z`, and `shape` fields. Use the 120 m LiDAR results for the supplementary paper protocol.

```bash
python evaluation/infer_manifest.py --manifest "$DEPTH_MANIFEST" \
  --model "$BAGEL_MODEL_DIR" --checkpoint "$CHECKPOINT" \
  --out "$DEPTH_PREDICTIONS/$MODEL_LABEL"

python evaluation/score_depth.py --manifest "$DEPTH_MANIFEST" \
  --root "$LIDAR_ROOT" --cache "$DEPTH_PREDICTIONS" --output "$DEPTH_SCORES" "$MODEL_LABEL"
```

</details>
