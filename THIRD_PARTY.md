# Third-party components

SAF uses the following upstream components. Their licenses and model/data terms remain in force. `scripts/setup_backends.py` fetches their source repositories separately; this package does not bundle pretrained weights.

| Component | Upstream | License location |
|---|---|---|
| RF-DETR | https://github.com/roboflow/rf-detr | upstream LICENSE |
| Ultralytics / YOLO26 | https://github.com/ultralytics/ultralytics | upstream LICENSE (AGPL-3.0 / commercial options) |
| SAM2.1 | https://github.com/facebookresearch/sam2 | upstream LICENSE |
| DINOv3 | https://github.com/facebookresearch/dinov3 | upstream LICENSE.md and model terms |
| Mask2Former | https://github.com/facebookresearch/Mask2Former | upstream LICENSE |
| Detectron2 | https://github.com/facebookresearch/detectron2 | upstream LICENSE |
| COCO API | https://github.com/cocodataset/cocoapi | upstream license |

The DINOv3 interface/adapter and Mask2Former configuration helpers in `saf/training/dino/` are adapted from the research implementation and rely on those upstream packages. `docs/source_manifest.json` records packaged components, adaptations, and checksums using repository-relative paths. Existing upstream source notices are preserved. Web photographs keep their original source licenses; obtaining an image does not transfer its copyright.
