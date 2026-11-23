# Data and collection

## Vocabulary

`webfruits.json` contains the union of the original and extended configurations: **127 distinct keys**. The current original file already imports the 96 extended entries; merging by key avoids counting them twice. All repeated entries were checked for equality. `webood.json` contains **38 separate keys**, with no overlap in collection keys. Entries include named varieties; these counts are not taxonomic species counts.

Each entry contains `display_name`, `output_subdir`, multilingual/cultivation/condition queries, Flickr queries, and GBIF/iNaturalist taxon names. Collection results retain source-specific metadata and resumable download records. Flickr requires an explicit API key; its compact release client uses the public REST API. Search, GBIF, and iNaturalist backends are adapted copies of the collection scripts. Image licensing remains attached to its source, not to this code.

## Training splits

The fruit recipe uses the following validation counts: SA-1B **5,000**, WebFruits **1,490**, PaperFruits **10,070**. PaperFruits has **150,086** training images. Preserve the published source exclusions and keep evaluation domains out of train/validation. WebOOD is a separate collection vocabulary.

The dataset figure reports the curated collections before holding out validation: WebFruits **570,459 = 568,969 train + 1,490 val**, and PaperFruits **160,156 = 150,086 train + 10,070 val**.

The released package contains queries, scripts, and examples. Full images, labels, and checkpoints are external inputs.

## COCO instances

RF-DETR and DINO training use one class, `fruit`. Preserve every visible instance as an independent annotation. COCO polygons and RLE masks are supported; image dimensions must match the stored pixels. After VLM annotation, `annotations.coco.json` refers to upright PNGs in the output's `images/` directory.

To prepare a native RF-DETR layout:

```bash
python -m saf.training.prepare_coco   --train-json data/train.json --train-images data/images   --val-json data/val.json --val-images data/images   --output data/rf_coco
```

This writes `train/_annotations.coco.json` and `valid/_annotations.coco.json`, with image links and one foreground category. Add `--copy-images` to create a self-contained dataset. Masks are preserved as polygons/RLE. `--max-train-images 1500000 --seed 42` selects a deterministic Pre pool; validation is left unchanged. Source-image overlap must also be checked by content when different filenames may refer to the same photograph.

DINO accepts the train/val COCO files directly with `--image-root`. YOLO uses its native segmentation layout:

```text
data/paperfruits_yolo/
├── data.yaml
├── images/train/ ... images/val/
└── labels/train/ ... labels/val/
```

```yaml
train: images/train
val: images/val
names: {0: fruit}
```

Omit `path` so the runner's absolute YAML filename supplies the dataset directory at runtime. The YAML itself stays portable alongside its `images/` and `labels/` folders.

Each YOLO label line is `0 x1 y1 x2 y2 ...` with coordinates normalized to the original image. Use the curated polygon export for YOLO; COCO RLE masks should not be silently replaced by their bounding boxes.

## BLOOM split groups

Every generated frame records the SHA-256 of its reference as `split_group`. Split by these groups before training. Generation changes geometry, visibility, and instance count; annotate generated frames anew rather than transferring the original masks.
