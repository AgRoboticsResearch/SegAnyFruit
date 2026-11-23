"""Native DINOv3 adapter + Mask2Former architecture and chunked inference."""
import os
from pathlib import Path
def build_cfg(args, run_dir: Path):
    """Programmatic equivalent of mask2former's coco instance config
    (maskformer2_R50_bs16_50ep.yaml) with our backbone, 1 class and the
    house input/solver recipe."""
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.MODEL.META_ARCHITECTURE = 'FrozenDINOv3MaskFormer'
    cfg.MODEL.BACKBONE.NAME = 'FrozenDINOv3Adapter'
    cfg.MODEL.MASK_ON = True
    cfg.MODEL.PIXEL_MEAN = [123.675, 116.28, 103.53]
    cfg.MODEL.PIXEL_STD = [58.395, 57.12, 57.375]
    cfg.MODEL.SEM_SEG_HEAD.NAME = 'MaskFormerHead'
    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = 255
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 1
    cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 1.0
    cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 256
    cfg.MODEL.SEM_SEG_HEAD.MASK_DIM = 256
    cfg.MODEL.SEM_SEG_HEAD.NORM = 'GN'
    cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME = 'MSDeformAttnPixelDecoder'
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ['res2', 'res3', 'res4', 'res5']
    cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES = ['res3', 'res4', 'res5']
    cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
    cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS = 6
    cfg.MODEL.MASK_FORMER.TRANSFORMER_DECODER_NAME = 'MultiScaleMaskedTransformerDecoder'
    cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE = 'multi_scale_pixel_decoder'
    cfg.MODEL.MASK_FORMER.DEEP_SUPERVISION = True
    cfg.MODEL.MASK_FORMER.NO_OBJECT_WEIGHT = 0.1
    cfg.MODEL.MASK_FORMER.CLASS_WEIGHT = 2.0
    cfg.MODEL.MASK_FORMER.DICE_WEIGHT = 5.0
    cfg.MODEL.MASK_FORMER.MASK_WEIGHT = 5.0
    cfg.MODEL.MASK_FORMER.HIDDEN_DIM = 256
    cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = 100
    cfg.MODEL.MASK_FORMER.NHEADS = 8
    cfg.MODEL.MASK_FORMER.DROPOUT = 0.1
    cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD = 2048
    cfg.MODEL.MASK_FORMER.ENC_LAYERS = 0
    cfg.MODEL.MASK_FORMER.PRE_NORM = False
    cfg.MODEL.MASK_FORMER.ENFORCE_INPUT_PROJ = False
    cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY = 32
    cfg.MODEL.MASK_FORMER.DEC_LAYERS = 10
    cfg.MODEL.MASK_FORMER.TRAIN_NUM_POINTS = 12544
    cfg.MODEL.MASK_FORMER.OVERSAMPLE_RATIO = 3.0
    cfg.MODEL.MASK_FORMER.IMPORTANCE_SAMPLE_RATIO = 0.75
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = True
    cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.OVERLAP_THRESHOLD = 0.8
    cfg.MODEL.MASK_FORMER.TEST.OBJECT_MASK_THRESHOLD = 0.8
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(range(480, 801, 32))
    cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING = 'choice'
    cfg.INPUT.MAX_SIZE_TRAIN = 1024
    cfg.INPUT.MIN_SIZE_TEST = 640
    cfg.INPUT.MAX_SIZE_TEST = 1024
    cfg.INPUT.CROP.ENABLED = True
    cfg.INPUT.CROP.TYPE = 'absolute_range'
    cfg.INPUT.CROP.SIZE = (1024, 1024)
    cfg.INPUT.FORMAT = 'RGB'
    cfg.INPUT.MASK_FORMAT = 'bitmask'
    cfg.INPUT.DATASET_MAPPER_NAME = 'mask_former_instance'
    cfg.DATASETS.TRAIN = ('fruit_train',)
    cfg.DATASETS.TEST = ('fruit_val',)
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.SOLVER.IMS_PER_BATCH = args.ims_per_batch
    cfg.SOLVER.BASE_LR = args.base_lr
    cfg.SOLVER.MAX_ITER = args.max_iter
    cfg.SOLVER.WEIGHT_DECAY = 0.05
    cfg.SOLVER.WEIGHT_DECAY_NORM = 0.0
    cfg.SOLVER.WEIGHT_DECAY_BIAS = 0.0
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0
    cfg.SOLVER.LR_SCHEDULER_NAME = 'WarmupPolyLR'
    cfg.SOLVER.POLY_LR_POWER = 0.9
    cfg.SOLVER.POLY_LR_CONSTANT_ENDING = 0.0
    cfg.SOLVER.WARMUP_ITERS = 1000
    cfg.SOLVER.WARMUP_FACTOR = 0.001
    cfg.SOLVER.WARMUP_METHOD = 'linear'
    cfg.SOLVER.CLIP_GRADIENTS.ENABLED = True
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE = 'full_model'
    cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE = 1.0
    cfg.SOLVER.CLIP_GRADIENTS.NORM_TYPE = 2.0
    cfg.SOLVER.AMP.ENABLED = args.amp
    cfg.SOLVER.CHECKPOINT_PERIOD = args.checkpoint_period
    cfg.TEST.EVAL_PERIOD = args.eval_period
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = str(run_dir)
    return cfg

def _register_chunked_maskformer():
    """Register "FrozenDINOv3MaskFormer": Mask2Former's MaskFormer with a
    chunked eval-time instance path.

    Official instance inference upsamples ALL 100 query masks to the NATIVE
    image resolution in one shot (MaskFormer.forward -> sem_seg_postprocess).
    Our peach/blueberry frames are up to 4096x4096: 100x4096x4096 float32 is
    6.7 GB (plus sigmoid/threshold temporaries) -> CUDA OOM even on a free
    24 GB card, then detectron2's retry_if_cuda_oom silently re-runs it on
    CPU (~30 GB host RAM) and the kernel OOM-kills the process.

    The chunked path below is mathematically identical (the upsample is
    per-query; bilinear chunks compose exactly) but never materializes more
    than 8 native-res float masks at once, and stores bool pred_masks
    (detectron2's own convention) instead of float. Training path is
    inherited UNCHANGED; upstream Mask2Former is not modified.
    """
    import torch
    import torch.nn.functional as F
    from detectron2.modeling import META_ARCH_REGISTRY
    from detectron2.structures import Boxes, ImageList, Instances
    from mask2former.maskformer_model import MaskFormer
    if 'FrozenDINOv3MaskFormer' in META_ARCH_REGISTRY:
        return
    _POST_CHUNK = 8

    @META_ARCH_REGISTRY.register()
    class FrozenDINOv3MaskFormer(MaskFormer):

        def forward(self, batched_inputs):
            if self.training or self.semantic_on or self.panoptic_on or (not self.instance_on):
                return super().forward(batched_inputs)
            images = [x['image'].to(self.device) for x in batched_inputs]
            images = [(x - self.pixel_mean) / self.pixel_std for x in images]
            images = ImageList.from_tensors(images, self.size_divisibility)
            features = self.backbone(images.tensor)
            outputs = self.sem_seg_head(features)
            mask_cls_results = outputs['pred_logits']
            mask_pred_results = F.interpolate(outputs['pred_masks'], size=(images.tensor.shape[-2], images.tensor.shape[-1]), mode='bilinear', align_corners=False)
            del outputs
            processed = []
            for b, input_per_image in enumerate(batched_inputs):
                image_size = images.image_sizes[b]
                height = input_per_image.get('height', image_size[0])
                width = input_per_image.get('width', image_size[1])
                r = self._chunked_instance_inference(mask_cls_results[b], mask_pred_results[b], image_size, (height, width))
                processed.append({'instances': r})
            return processed

        def _chunked_instance_inference(self, mask_cls, mask_pred, image_size, out_hw):
            """Same math as MaskFormer.sem_seg_postprocess +
            instance_inference, chunked over queries."""
            scores = F.softmax(mask_cls, dim=-1)[:, :-1]
            labels = torch.arange(self.sem_seg_head.num_classes, device=self.device).unsqueeze(0).repeat(self.num_queries, 1).flatten(0, 1)
            scores_per_image, topk = scores.flatten(0, 1).topk(self.test_topk_per_image, sorted=False)
            labels_per_image = labels[topk]
            qidx = topk // self.sem_seg_head.num_classes
            n = len(topk)
            pred_masks = torch.zeros(n, out_hw[0], out_hw[1], dtype=torch.bool, device=self.device)
            mask_scores = torch.zeros(n, device=self.device)
            for s in range(0, n, _POST_CHUNK):
                idx = qidx[s:s + _POST_CHUNK]
                pc = mask_pred[idx][:, :image_size[0], :image_size[1]]
                pc = F.interpolate(pc.unsqueeze(0), size=out_hw, mode='bilinear', align_corners=False).squeeze(0)
                pm = pc > 0
                sig = pc.sigmoid()
                mask_scores[s:s + _POST_CHUNK] = (sig.flatten(1) * pm.flatten(1)).sum(1) / (pm.flatten(1).sum(1) + 1e-06)
                pred_masks[s:s + _POST_CHUNK] = pm
                del pc, sig
            result = Instances(out_hw)
            result.pred_masks = pred_masks
            result.pred_boxes = Boxes(torch.zeros(n, 4))
            result.scores = scores_per_image * mask_scores
            result.pred_classes = labels_per_image
            return result
