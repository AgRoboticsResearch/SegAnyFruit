<div align="center">

# SegAnyFruit (SAF)
### Fruit instance segmentation across species and orchards

**Collect → Annotate → Pre-train → Mid-train → Post-train**

[Quick start](#quick-start) · [Training](#train-a-student) · [BLOOM](#bloom-video-augmentation) · [Results](#results) · [Installation](docs/installation.md)

</div>

![SegAnyFruit overview](assets/overview.png)

SAF turns broad visual knowledge and automatically labeled fruit images into compact, prompt-free segmentation models. The same **Pre–Mid–Post** recipe supports RF-DETR, YOLO26-seg, and DINOv3 with Mask2Former. Foundation models provide annotations offline; the deployed student predicts fruit masks directly from images.

This repository contains the collection vocabulary and crawlers, VLM + SAM2.1 annotation, **BLOOM** video augmentation, and three training entry points. Figures and demo previews below are from the accompanying study.

## See it work

SAF-RF-DETR-XL predictions in familiar orchards and unseen scenes.

### In-domain

| Blueberry | Bayberry |
|:---:|:---:|
| ![Blueberry](assets/in_domain_01.gif) | ![Bayberry](assets/in_domain_02.gif) |
| [Full video](assets/in_domain_01.mp4) | [Full video](assets/in_domain_02.mp4) |

| Peach | Strawberry |
|:---:|:---:|
| ![Peach](assets/in_domain_03.gif) | ![Strawberry](assets/in_domain_04.gif) |
| [Full video](assets/in_domain_03.mp4) | [Full video](assets/in_domain_04.mp4) |

### Out-of-domain (OOD)

| Citrus | Durian and banana | Pear |
|---|:---:|:---:|
| ![Citrus](assets/ood_01.gif) | ![Durian and banana](assets/ood_02.gif) | ![Pear](assets/ood_03.gif) |
| [Full video](assets/ood_01.mp4) | [Full video](assets/ood_02.mp4) | [Full video](assets/ood_03.mp4) |

*Four-second looping previews; full MP4 videos are linked below each clip.*

### Image gallery

![In-domain and out-of-domain segmentation](assets/in_domain_ood_comparison.png)

## What is included?

| Module | Purpose | Entry point |
|---|---|---|
| Collection | Search engines, Flickr, GBIF, and iNaturalist | `python -m saf.collection.crawl` |
| Automatic annotation | VLM interior points → SAM2.1 masks → duplicate removal | `python -m saf.annotation.annotate` |
| BLOOM | One reference → 20 controlled videos → sampled frames | `python -m saf.bloom.generate` |
| RF-DETR-XL | Pre / Mid / Post training | `scripts/train_rf_detr_xl.sh` |
| YOLO26m-seg | Pre / Mid / Post training | `scripts/train_yolo26m_seg.sh` |
| DINOv3+M2F | Pre / Mid / Post training | `scripts/train_dinov3_m2f.sh` |
| Evaluation | COCO mask metrics from saved predictions | `python -m saf.evaluate` |

## Quick start

Use Python 3.10 or later, and run commands from the repository root. Install each training backend in its own environment; see [installation](docs/installation.md).

```bash
python -m pip install -e .
python -m saf.collection.crawl --list
python -m saf.collection.crawl --fruit apple mango --sources search --dry-run
bash scripts/train_rf_detr_xl.sh --stage post --output outputs/rf_post --dry-run
python -m unittest discover -s tests -v
```

These commands list queries, inspect a recipe, and run CPU checks. They do not download models, train, or make paid API calls.

### Collect fruit images

![WebFruits and PaperFruits](assets/datasets.png)

- **WebFruits:** 127 collection entries, including named varieties. `configs/fruits/webfruits.json` merges the original and extended vocabularies without duplicate keys.
- **WebOOD:** 38 separate collection entries in `configs/fruits/webood.json`.
- **PaperFruits:** curated instances from published datasets, with masks obtained from native annotations, box prompts, text prompts, or image-derived foreground cues.

```bash
python -m pip install -r requirements/collection.txt
python -m saf.collection.crawl --vocabulary webfruits --fruit apple mango   --sources search gbif inat --max-images 500 --output data/webfruits
# Flickr additionally requires FLICKR_API_KEY in the environment.
```

Queries retain common names, scientific names, multilingual aliases, growing conditions, and appearance changes. Download records preserve available source metadata. Image collection is followed by annotation and curation; a downloaded image is not automatically a training example. [Data formats and split preparation →](docs/data.md)

### Annotate with VLM + SAM2.1

The VLM identifies individual targets and places points on their visible interiors. SAM2.1 then produces three mask candidates per point group. We retain the highest-quality candidate and remove a lower-scoring duplicate only when its intersection covers **more than 90% of both masks**.

```bash
export QWEN_API_KEY="YOUR_KEY"
export QWEN_BASE_URL="YOUR_OPENAI_COMPATIBLE_V1_URL"
python -m saf.annotation.annotate --input data/images --output outputs/annotations   --sam-checkpoint weights/sam2.1_hiera_base_plus.pt --strategy ensemble
```

| Strategy | Points per fruit | VLM calls/image | Average Mask AP₅₀:₉₅ |
|---|---:|---:|---:|
| Original, without deduplication | 1 | 1 | 58.63 |
| Original + deduplication | 1 | 1 | 59.35 |
| Refined + first point + deduplication | 1 | 1 | 60.21 |
| Refined + deduplication | 1–3 | 1 | 60.41 |
| Original + refined + deduplication | 1 / 1–3 | 2 | **62.49** |

These are the prompt/candidate comparisons in supplementary Table S1. `--strategy original --no-dedup` selects the baseline; `--strategy refined --first-point` selects the first-point comparison. Refined boxes guide the VLM's localization; **only points are passed to SAM2.1**. Masks are stored as COCO RLE, together with point responses and hashes for resuming.

A task-specific [underwater prompt](saf/annotation/prompts/underwater.txt) is included and can be selected with `--prompt-file`. [Annotation details →](docs/annotation.md)

### BLOOM video augmentation

![Twenty BLOOM conditions](assets/bloom.png)

BLOOM expands a reference image through six condition families: **viewpoint, lighting, scale, density, surface appearance, and maturity**. Species profiles specify morphology and preservation constraints.

```bash
# Offline: write the 20 prompts and the generation plan.
python -m saf.bloom.generate prepare --image data/apple.jpg --species apple   --duration 5 --output outputs/bloom/apple

# Online: submit and resume generation jobs through your Seedance provider.
export SEEDANCE_API_KEY="YOUR_KEY"
export SEEDANCE_TASKS_URL="YOUR_SEEDANCE_TASKS_ENDPOINT"
python -m saf.bloom.generate run --output outputs/bloom/apple
python -m saf.bloom.generate extract --output outputs/bloom/apple
```

Twenty 5-second clips sampled at 1 fps yield up to **100 candidate frames per reference**. Generated frames need fresh instance annotations. Keep each reference and all its descendants in the same data split. The prompt code also supports the 4-second illustration setting and four optional combined conditions. [Generation settings and outputs →](docs/bloom.md)

### Train a student

Each stage starts a fresh optimizer and schedule from the previous stage's validation-selected weights. `--resume` restores a run within the same stage. All batch sizes below are **global**.

```bash
# RF-DETR expects a COCO directory with train/ and valid/.
bash scripts/train_rf_detr_xl.sh --stage post --data data/paperfruits_coco   --init weights/rf_mid_best.pth --gpus 8 --batch-size 128 --output outputs/rf_post

# YOLO expects its native instance-polygon data.yaml.
bash scripts/train_yolo26m_seg.sh --stage post --data data/paperfruits_yolo/data.yaml   --init weights/yolo_mid_best.pt --gpus 8 --batch-size 384 --output outputs/yolo_post

# DINO uses COCO annotations and a local DINOv3-B/16 backbone.
bash scripts/train_dinov3_m2f.sh --stage post   --train-json data/paperfruits/train.json --val-json data/paperfruits/val.json   --image-root data/paperfruits --backbone-weights weights/dinov3/model.safetensors   --init weights/dino_mid_best.pth --gpus 8 --batch-size 96 --output outputs/dino_post
```

Change `--stage` to `pre` or `mid` to load that stage's settings. The source data and initialization remain explicit arguments. Use a lower global batch on smaller hardware. [Full training guide and checkpoint formats →](docs/training.md)

## Results

**Mask AP₅₀:₉₅**, 0–100 scale, from Table 1 of the supplied paper. The average gives equal weight to the seven datasets.

| Model | Input | WebTest | MSU | KFuji | Mango | StrawDI | Tomato | WebOOD | Average |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grounded SAM 2 | 1024² | 44.06 | 47.08 | 43.93 | 92.13 | 59.02 | 63.35 | 50.37 | 57.13 |
| SAM 3 | 1008² | 59.50 | 60.10 | 35.36 | 90.49 | 66.31 | 74.07 | 64.30 | 64.30 |
| SAF-YOLO26m-seg | 640² | 53.94 | 49.33 | **49.45** | 92.25 | 70.29 | 57.48 | 62.28 | 62.14 |
| SAF-DINOv3+M2F | short 640, long ≤1024 | 58.86 | 56.57 | 46.64 | 92.69 | 71.34 | 65.79 | 63.32 | 65.03 |
| **SAF-RF-DETR-XL** | 624² | **64.01** | **60.14** | 48.39 | **94.21** | **75.33** | 72.95 | **68.38** | **69.06** |

[Mask AP₅₀ values and evaluation settings →](docs/results.md)

## Repository map

```text
SAF-code/
├── README.md
├── assets/           # figures, looping previews, and full videos
├── configs/          # 127 + 38 fruit vocabularies, BLOOM profiles, training recipes
├── saf/
│   ├── collection/  # source-specific downloaders and a unified entry point
│   ├── annotation/  # prompts, point parsing, SAM2.1 masks, deduplication
│   ├── bloom/       # prompt bank, Seedance jobs, frame extraction
│   └── training/    # RF-DETR, YOLO, DINOv3+Mask2Former runners
├── scripts/         # three training launchers and backend setup
├── docs/            # installation, formats, recipes, results, illustrated assets
├── requirements/    # optional dependencies by module
└── tests/           # CPU checks for shared algorithmic logic
```

Data and model weights are supplied separately. API keys are read from environment variables; `.env.example` lists their names. Third-party frameworks retain their upstream licenses; see [THIRD_PARTY.md](THIRD_PARTY.md). Packaged components, adaptations, and checksums are recorded in [source_manifest.json](docs/source_manifest.json).
