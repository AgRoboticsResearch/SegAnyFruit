# Training the three students

The three launch scripts select stage settings from `configs/training/`. They run native model losses and loaders. DINOv3's adapter and Mask2Former architecture are copied from the experimental implementation; the RF-DETR and YOLO entry points use their native backend APIs.

## Stage configuration

| Model | Stage | Input | Global batch | Optimizer | LR | Backbone/encoder LR | Epoch cap |
|---|---|---|---:|---|---:|---:|---:|
| RF-DETR-XL | Pre | 624² | 32 | AdamW | 1e-4 | 1e-5 | one selected-pool pass |
| RF-DETR-XL | Mid | 624² | 160 | AdamW | 5e-5 | 5e-6 | 20 |
| RF-DETR-XL | Post | 624² | 128 | AdamW | 5e-5 | 5e-6 | 60 |
| YOLO26m-seg | Pre | 1024² | 48 | AdamW | 1e-3 | native grouping | one selected-pool pass |
| YOLO26m-seg | Mid | 1024² | 64 | AdamW | 5e-5 | native grouping | 20 |
| YOLO26m-seg | Post | 640² | 384 | MuSGD | 1e-2 | native grouping | 50 |
| DINOv3+M2F | Pre | short 480–800, long ≤1024 | 64 | AdamW | 1e-4 | 1e-5 | one selected-pool pass |
| DINOv3+M2F | Mid | same | 96 | AdamW | 5e-5 | frozen | 20 |
| DINOv3+M2F | Post | same | 96 | AdamW | 5e-5 | frozen | 20 |

Paper Pre exposure is approximately 1.5 million SA-1B images, rather than a full pass through SA-1B. These portable entry points express that budget as one pass over a preselected pool; prepare the pool before launching. Historical streaming runs and their intermediate validation cadence are not re-created by this one-pass setting. Native loaders, augmentation, and schedules belong to the pinned backend versions. The scripts provide the shared stage recipe, not historical optimizer-state archives.

RF batches are per-rank internally; CLI `--batch-size` is global. The listed Post batch can be increased to 160 for RF or reduced to 60 for DINO on a compatible GPU count. Changing global batch changes optimizer-update counts. YOLO uses native batch-scaled weight decay: nominal 5e-4 gives 3e-3 at global batch 384 / nbs 64. DINO weight decay is 0.05; RF is 5e-4.

## Pre → Mid → Post

Use separate output directories. Start Pre from official weights, Mid from Pre's best checkpoint, and Post from Mid's best checkpoint. To omit Pre in a control, initialize Mid from official weights. In every case, `--init` transfers weights into a fresh optimizer/schedule. Only `--resume` means continuation of the same stage.

```bash
bash scripts/train_rf_detr_xl.sh --stage pre --data data/sa1b_1500k   --init weights/rf_official.pth --output outputs/rf_pre
# Set RF_PRE_BEST to the validation-selected native checkpoint written by this run.
bash scripts/train_rf_detr_xl.sh --stage mid --data data/webfruits_coco   --init "$RF_PRE_BEST" --output outputs/rf_mid
# Then pass the Mid best checkpoint to the Post command in README.md.
```

RF-DETR selects EMA mask AP and retains native complete-epoch checkpoint files. YOLO's trainer selects mask AP rather than mixed box/mask fitness, uses native EMA validation, and saves every epoch. DINO selects `segm/AP` and writes `model_best.pth` plus epoch-named snapshots. DINO's native infinite sampler defines data-epoch boundaries by `ceil(number_of_training_images / global_batch)` updates.

The shared stopping rule requires both validation mask AP and epoch-average training loss to remain unimproved for five checks. The epoch cap still applies. RF and DINO save the policy in checkpoint state; YOLO stores it in `plateau.json` in the run directory. Keep that file when resuming YOLO. Do not select checkpoints using test AP.

## Checkpoints and data

RF input: `train/` and `valid/`, each with `_annotations.coco.json` and images. YOLO input: native segmentation YAML/polygon labels. DINO input: train/validation COCO files and a shared image root. All target annotations represent one foreground class.

- RF: official or SAF native RF-DETR weights; use a native Lightning `.ckpt` for full-state resume.
- YOLO: official or SAF `*.pt`; use `weights/last.pt` for resume.
- DINO: `--backbone-weights` is required in all stages. `--init` loads an adapter/head checkpoint for Mid/Post. Detectron2 full-state resume expects the checkpoint and its run directory/last_checkpoint marker to remain together.

Each run records the stage, resolved configuration, arguments, and initialization hash. Outputs and model weights are excluded from the source package. Read [installation](installation.md) for compiled backend dependencies.
