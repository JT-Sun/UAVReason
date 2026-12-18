# Running UAVReason with BAGEL

The repository provides data preparation, joint fine-tuning, inference, and evaluation code. The paper is [Can Vision-Language Models Think from the Sky?](https://arxiv.org/abs/2604.05377). Start with the [data guide](../README_en.md) and [BAGEL installation instructions](https://github.com/bytedance-seed/BAGEL). The lab reproduction used BAGEL commit `a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f`, Python 3.10, PyTorch 2.5.1 with CUDA 12.1, and Transformers 4.49 for BAGEL inference. The separate Qwen3-VL judge used Transformers 4.57.1. Set up a separate environment for the judge.

## Prepare inputs

Download the UAVScenes RGB and masks, the UAVReason depth data, and the UAVReason annotations from the links on the [project homepage](../README.md). Under `DATA_ROOT`, put RGB and masks in `UAVScenes/` and the depth sequences in `UAVReason_depth/`. Put the split-suffixed text annotations and the eight generation JSONL files per split in the annotations directory, with generation files under `for_unified_edit_jsonl/{train,test}`.

```bash
pip install -r requirements-uavreason.txt
python training/prepare.py --data-root "$DATA_ROOT" --annotations "$ANNOTATIONS" --output "$PREPARED"
python evaluation/prepare.py --prepared "$PREPARED" --output "$EVAL_INPUT"
```

Choose new output directories. Preparation checks source paths, image placeholders and target counts. Generated Parquet rows contain image paths, so keep the referenced dataset available. Use the manifest to record the files and counts. Preparation fills the sample counts in the [joint dataset configuration](../training/configs/joint_256.yaml) and saves the resolved configuration as `uav_mix_main.yaml`. The evaluation preparer uses the supplied test split. To reproduce a fixed-subset result, use the corresponding fixed manifest with its original membership and order. The paper, historical mini sweep and later fixed subsets have different denominators.

## Train

```bash
bash training/launch.sh "$BAGEL_ROOT" "$BAGEL_MODEL_DIR" "$PREPARED" "$RUN_DIR" 8
```

The launch command is a portable joint-training recipe using upstream FSDP. It uses initial BAGEL EMA weights, cosine decay from 8e-6 to 1e-7, 500 warmup steps and a 10,000-step schedule. The generation-to-understanding mixture weight and MSE-to-CE loss weight are both 2:1. The VAE data transform uses an upper bound of 256. Generation ViT uses bounds 224–448 and the understanding branch uses 378–448. NPY depth training defaults to clipping at 120 m with nearer ranges rendered lighter. Runs that use a sequence holdout must apply that holdout before creating the training manifest.

The portable launcher starts a fresh run and requires enough CPU RAM for upstream initialization across all ranks. Record training data manifest, seed, rank count, optimizer state and checkpoint hash if reporting results. The supplementary Joint 4k checkpoint comes from an eight-rank run with a flight holdout and 4,000 completed optimizer updates. Its saved step label is `0003999`. Model-only loading and full optimizer-state continuation are distinct operations.

## Predict and score

```bash
export PYTHONPATH="$BAGEL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate.py \
  --model-path "$BAGEL_MODEL_DIR" --checkpoint "$CHECKPOINT" \
  --gt-root "$EVAL_INPUT" --out-root "$PREDICTIONS" \
  --resolution 448 --num-timesteps 20 --dtype bf16 --seg-snap --inference-only

CUDA_VISIBLE_DEVICES=0 python evaluation/evaluate.py \
  --model-path "$BAGEL_MODEL_DIR" --gt-root "$EVAL_INPUT" \
  --out-root "$PREDICTIONS" --eval-only --seg-snap \
  --eval-kid --kid-subset-size 1000 --inception-local "$INCEPTION_WEIGHTS" \
  --eval-clip --clip-local "$CLIP_MODEL" \
  --eval-paired --dino-local "$DINO_MODEL" --vgg-local "$VGG_WEIGHTS"
```

For the reasoning-only checkpoint, restrict the evaluation manifest to language tasks and use `--load-mode overlay --base-checkpoint "$BAGEL_MODEL_DIR/ema.safetensors"`. The reasoning-only file omits generation tensors. The loader fills those tensors from the base checkpoint and checks shapes, so any generation in this mode would include pretrained weights.

For a quick smoke run, choose a new prediction directory and pass `--sample-vqa1f 2 --sample-vqa2f 2 --sample-caption 2 --sample-rgb 2`. For RGB→segmentation with source RGB conditioned through ViT alone, add `--seg-vit-only --seg-seed-by-stem --seed 42` and record the generation size. Use the same options and input manifests when scoring a paired comparison. Some historical pipelines use a 256×256 metric grid regardless of the image generation size. For conditions from depth arrays, explicitly record the chosen encoding and use `--depth-dmax 80 --depth-near-white` where the verified input protocol specifies that setting.

Text scores include normalized exact match, token F1, BLEU-4 and CIDEr. The segmentation scorer uses a palette and cumulative confusion matrix. KID takes matching real and generated distributions. CLIP uses the model's diagonal image-text logits and DINOv2 uses cosine similarity of paired CLS embeddings. The optional legacy `fid` command reports the squared distance between feature means. Record it as FD when comparing results. Match the metric model revisions, pre-processing, class list, sample counts and generation parameters before comparing independent runs.

The optional local judge is called as `python evaluation/judge.py MANIFEST PREDICTION_ROOT OUT JUDGE_MODEL evaluation/judge_rubric.py MODEL_LABEL`. Each manifest row contains `id, task, sequence, subtype, question, images, gt`. Each `PREDICTION_ROOT/MODEL_LABEL/ID.json` contains matching `question, images, gt` plus `answer`. The judge scores VQA with boolean semantic and strict fields and scores captioning from 1 to 10. Parse failures are counted separately.

## Optional depth protocol

Use `evaluation/infer_manifest.py --manifest MANIFEST --model BAGEL_MODEL_DIR --checkpoint CHECKPOINT --out OUT` for stable-ID text or depth inference. The manifest includes `id, task, images, question`. A depth task is named `rgb2depth` and uses ViT-only source conditioning. Depth scores are computed by `evaluation/score_depth.py --root LIDAR_ROOT --manifest MANIFEST --cache PREDICTION_ROOT --output OUT MODEL_LABEL`. Each prediction is `PREDICTION_ROOT/MODEL_LABEL/ID.png`. Each manifest record also contains `sequence` and a `gt` path to its dense axial depth array. Synchronised LiDAR arrays under `LIDAR_ROOT/lidar/sparse_depth/ID.npz` contain `uv` pixel coordinates, `z` axial distances in meters, and `shape` as height and width. The scorer reports dense and LiDAR results separately, with 80 m and 120 m decoding and pixel-weighted AbsRel, RMSE and δ₁.

## Interpreting results

Use the paper for its reported main-table values. Fixed-subset reruns use separately identified checkpoints and protocols. For example, the Joint 4k supplementary RGB→segmentation result is 0.1378 mIoU on 100 fixed frames with ViT-only conditioning and 18 classes. The 160-question lexical experiment uses 40 examples per understanding task. Report its counts alongside its scores. Metric changes across weight versions, image conditioning modes and split selections should be reported independently.

Model weights are distributed separately from the code. To evaluate a fine-tuned run, use one of its saved checkpoints. The base model for training is [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT).

The BAGEL-derived code is accompanied by [the upstream Apache 2.0 license](../evaluation/LICENSE-BAGEL). Dataset terms are governed by their source repositories.
