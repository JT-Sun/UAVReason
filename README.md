<div align="center">

# UAVReason

### Can Vision-Language Models Think from the Sky?<br>Unifying UAV Reasoning and Generation

**Accepted at ICLR 2027**

Jintao Sun · Gangyi Ding · Donglin Di · Hu Zhang · Zhedong Zheng

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square)](https://arxiv.org/abs/2604.05377)
[![Hugging Face datasets](https://img.shields.io/badge/Hugging%20Face-Datasets-ffd21e?style=flat-square)](#datasets-and-model)
[![BAGEL](https://img.shields.io/badge/Backbone-BAGEL-4075d4?style=flat-square)](https://github.com/bytedance-seed/BAGEL)
[![Reproduction](https://img.shields.io/badge/Guide-Reproduction-15846c?style=flat-square)](docs/REPRODUCTION.md)

[Datasets and model](#datasets-and-model) · [Quick start](#quick-start) · [Code layout](#code-layout) · [中文数据指南](README_zh.md)

<img src="assets/uavreason-overview.png" width="920" alt="UAVReason paper overview showing single-frame and two-frame aerial reasoning and RGB, depth, and semantic generation examples">

</div>

UAVReason benchmarks what vision-language models can infer and generate from downward-facing UAV imagery. It combines UAVScenes RGB frames and semantic masks with aligned depth, visual question answering, and cross-modal generation annotations. This repository provides the data preparation, fine-tuning, and evaluation code for the [BAGEL](https://github.com/bytedance-seed/BAGEL) experiments.

| Task family | Tasks |
| --- | --- |
| Understanding | Single-frame VQA, two-frame temporal VQA, heading-aware VQA, and scene captioning |
| Cross-modal generation | RGB-to-depth, RGB-to-segmentation, and RGB synthesis conditioned on text and depth, segmentation, or both |
| Reconstruction | RGB, depth, and segmentation reconstruction |

<details>
<summary><strong>See annotated examples from the paper</strong></summary>
<br>
<img src="assets/uavreason-benchmark.png" width="920" alt="Annotated UAV examples pairing overhead RGB frames with depth maps, semantic masks, and spatial or temporal questions">
</details>

## Datasets and model

| Resource | Contents |
| --- | --- |
| [UAVReason annotations on Hugging Face](https://huggingface.co/datasets/jarvissun/UAVReason_vqa) | VQA, captions, and generation JSONL files |
| [UAVReason depth on Hugging Face](https://huggingface.co/datasets/jarvissun/UAVReason_depth) | Depth arrays, visualizations, and statistics |
| [UAVScenes](https://github.com/sijieaaa/UAVScenes) | Source RGB frames and segmentation masks |
| [BAGEL code](https://github.com/bytedance-seed/BAGEL) · [BAGEL-7B-MoT weights](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) | Upstream implementation and base checkpoint for fine-tuning |

Follow the [English](README_en.md) or [Chinese](README_zh.md) data guide for filenames and modality layout. For evaluation of a fine-tuned UAVReason model, point the evaluator to a checkpoint produced by your run.

## Quick start

Clone both repositories. Follow [upstream BAGEL setup](https://github.com/bytedance-seed/BAGEL) for the CUDA environment, then install the UAVReason dependencies. The tested version details are in the [reproduction guide](docs/REPRODUCTION.md).

```bash
git clone https://github.com/bytedance-seed/BAGEL.git
git clone https://github.com/JT-Sun/UAVReason.git
export BAGEL_ROOT="$PWD/BAGEL"
cd UAVReason
python -m pip install -r requirements-uavreason.txt
```

<details>
<summary><strong>Download the Hugging Face files</strong></summary>

```bash
export DATA_ROOT="$PWD/data"
export ANNOTATIONS="$DATA_ROOT/UAVReason_vqa"
export BAGEL_MODEL_DIR="$PWD/models/BAGEL-7B-MoT"

hf download jarvissun/UAVReason_vqa --repo-type dataset --local-dir "$ANNOTATIONS"
hf download jarvissun/UAVReason_depth --repo-type dataset --local-dir "$DATA_ROOT/UAVReason_depth"
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir "$BAGEL_MODEL_DIR"
```

Place the RGB and segmentation files from UAVScenes in `$DATA_ROOT/UAVScenes/`. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) if your environment does not provide `hf`.

</details>

Prepare the train and test data, then run the eight-GPU joint fine-tuning recipe. Use new output directories for each run.

```bash
export PREPARED="$PWD/prepared"
export RUN_DIR="$PWD/run_joint"

python training/prepare.py \
  --data-root "$DATA_ROOT" --annotations "$ANNOTATIONS" --output "$PREPARED"

bash training/launch.sh "$BAGEL_ROOT" "$BAGEL_MODEL_DIR" "$PREPARED" "$RUN_DIR" 8
```

The [joint configuration](training/configs/joint_256.yaml) uses a 2:1 generation-to-understanding sampling weight and fills the dataset counts from the prepared files. The launcher uses cosine decay from `8e-6` to `1e-7`, 500 warmup steps, and a 10,000-step schedule with checkpointing every 1,000 steps. See the [reproduction guide](docs/REPRODUCTION.md) for evaluation commands, the metric protocols, and the split and checkpoint conventions used in comparisons.

## Code layout

```text
UAVReason/
├── training/
│   ├── configs/joint_256.yaml    # Image transforms and task mixture
│   ├── prepare.py               # Rewrite annotation paths and build Parquet shards
│   ├── launch.sh                # Launch BAGEL fine-tuning with torchrun
│   ├── train_uavreason.py       # Register UAVReason with upstream BAGEL training
│   └── uav_loader.py            # Read image paths and depth arrays
├── evaluation/
│   ├── prepare.py               # Build evaluation inputs from the test split
│   ├── evaluate.py              # Generate predictions and compute benchmark scores
│   ├── infer_manifest.py        # Run manifest-based text and depth inference
│   ├── judge.py                 # VQA and captioning judge
│   └── score_depth.py           # Dense and LiDAR depth metrics
├── docs/REPRODUCTION.md         # Setup, fine-tuning, and evaluation commands
└── requirements-uavreason.txt
```

## Citation

```bibtex
@article{sun2026visionlanguagemodelsthinksky,
  title   = {Can Vision-Language Models Think from the Sky? Unifying UAV Reasoning and Generation},
  author  = {Sun, Jintao and Ding, Gangyi and Di, Donglin and Zhang, Hu and Zheng, Zhedong},
  journal = {arXiv preprint arXiv:2604.05377},
  year    = {2026}
}
```

## Acknowledgments

The training and inference implementation builds on [ByteDance Seed's BAGEL](https://github.com/bytedance-seed/BAGEL), and the benchmark uses imagery and semantic masks from [UAVScenes](https://github.com/sijieaaa/UAVScenes). The [upstream Apache 2.0 license](evaluation/LICENSE-BAGEL) accompanies the BAGEL-derived code.
