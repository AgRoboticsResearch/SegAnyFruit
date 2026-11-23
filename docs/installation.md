# Installation

Use separate environments for collection/annotation, RF-DETR, YOLO, and DINOv3+M2F. All commands below run from the repository root. The release uses editable installation so the configuration and prompt files remain accessible.

## Common utilities

```bash
python -m pip install -e .
python -m pip install -r requirements/collection.txt
```

Install `ffmpeg` and `ffprobe` for BLOOM frame extraction and video handling. Collection uses CPU only.

## Model backends

Install a CUDA-enabled PyTorch build matching your machine first. `configs/backends.json` records source revisions captured during repository preparation. The setup helper prints its commands with `--dry-run` and installs only with `--install`.

```bash
# RF-DETR environment (tested configuration: PyTorch 2.7.1 + CUDA 12.8)
python scripts/setup_backends.py --backend rf --install
python -m pip install -e .

# YOLO environment; pinned source includes YOLO26 and MuSGD
python scripts/setup_backends.py --backend yolo --install
python -m pip install -e .

# SAM2.1 environment
python scripts/setup_backends.py --backend sam2 --install
python -m pip install -r requirements/annotation.txt
python -m pip install -e .
```

Download **SAM2.1 Hiera base-plus** through the [official SAM2 repository](https://github.com/facebookresearch/sam2). Pass its checkpoint explicitly to `--sam-checkpoint`. The default Hydra configuration is `configs/sam2.1/sam2.1_hiera_b+.yaml`.

## DINOv3 + Mask2Former

```bash
python scripts/setup_backends.py --backend dino --install
python -m pip install -r requirements/dino.txt
python -m pip install -e .
cd third_party/Mask2Former/mask2former/modeling/pixel_decoder/ops
bash make.sh
```

The Detectron2 and Mask2Former extensions must be compiled for the active PyTorch/CUDA environment. Return to the SAF repository root before launching training. Obtain DINOv3-B/16 backbone weights from the [official DINOv3 release](https://github.com/facebookresearch/dinov3) and supply the compatible `model.safetensors` exported for the timm ViT-B/16 model.

By default, the runner locates `third_party/Mask2Former` and `third_party/dinov3`. To reuse installations elsewhere, set `MASK2FORMER_REPO` and `DINOV3_REPO` to their source directories. The adapter is included in `saf/training/dino/`; it loads backbone weights locally.

## API services

Credentials are read from the process environment. `.env.example` contains empty fields; the Python tools do not automatically load `.env`. If using a private local file, copy the example to `.env`, fill the required values, and explicitly load it in your shell:

```bash
set -a
. ./.env
set +a
```

Keep `.env` outside submitted archives. `FLICKR_API_KEY` enables Flickr collection. Optional GBIF bulk downloads use `GBIF_USERNAME` and `GBIF_PASSWORD`; the normal occurrence-search route does not require them.

For VLM annotation, `QWEN_BASE_URL` is an OpenAI-compatible base URL ending in `/v1`; the code appends `/chat/completions`. `QWEN_API_KEY` authenticates requests. The model identifier can be changed with `--model`.

For BLOOM, `SEEDANCE_TASKS_URL` is the complete task-creation endpoint; polling appends `/<task_id>`. The client uses the Seedance first-frame task schema. Model availability, duration options, and pricing depend on the endpoint. No API call is made by `prepare` or `--dry-run`.
