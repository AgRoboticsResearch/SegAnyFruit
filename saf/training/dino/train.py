"""Distributed DINOv3-B/16 + Mask2Former training on class-agnostic COCO masks."""
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from saf.common import ROOT, read_json, relative_path
from saf.training.policy import Plateau

class TrainingConverged(Exception):
    pass

def worker(args, settings):
    os.environ['DINOV3_WEIGHTS'] = str(args.backbone_weights.resolve())
    os.environ['DINOV3_TRAIN_BACKBONE'] = '1' if args.stage == 'pre' else '0'
    os.environ.setdefault('DINOV3_REPO', str(ROOT / 'third_party/dinov3'))
    mask_repo = Path(os.environ.get('MASK2FORMER_REPO', ROOT / 'third_party/Mask2Former'))
    sys.path[:0] = [str(mask_repo), str(Path(__file__).parent)]
    import torch
    import detectron2.utils.comm as comm
    from detectron2.data.datasets import register_coco_instances
    from detectron2.engine import HookBase
    from detectron2.evaluation import COCOEvaluator
    from detectron2.utils.logger import setup_logger
    from train_net import Trainer
    import d2_dinov3  # Registers the backbone copied from the experiment.
    from saf.training.dino.architecture import build_cfg, _register_chunked_maskformer
    _register_chunked_maskformer()
    setup_logger(output=str(args.output), distributed_rank=comm.get_rank())
    train_size = len(read_json(args.train_json)['images'])
    period = math.ceil(train_size / settings['global_batch'])
    ns = SimpleNamespace(num_workers=args.workers, ims_per_batch=settings['global_batch'],
        base_lr=settings['lr'], max_iter=period * settings['epochs'], amp=True,
        checkpoint_period=period, eval_period=period, seed=args.seed)
    config = build_cfg(ns, args.output)
    config.MODEL.WEIGHTS = str(args.resume or args.init or '')
    config.SOLVER.WARMUP_ITERS = min(period, 1000)
    config.TEST.DETECTIONS_PER_IMAGE = 100
    config.freeze()
    for name, path in [('fruit_train', args.train_json), ('fruit_val', args.val_json)]:
        register_coco_instances(name, {}, str(path.resolve()), str(args.image_root.resolve()))

    class JointSelection(HookBase):
        def __init__(self):
            self.policy = Plateau(settings['patience'])

        def state_dict(self):
            return self.policy.state_dict()

        def load_state_dict(self, state):
            self.policy.load_state_dict(state)

        def after_step(self):
            step = self.trainer.iter + 1
            if step % period and step != self.trainer.max_iter:
                return
            results = self.trainer._last_eval_results
            decision = None
            if comm.is_main_process():
                ap = float(results['segm']['AP'])
                loss = float(self.trainer.storage.history('total_loss').avg(period))
                improved, stop = self.policy.update(ap, loss)
                if improved:
                    self.trainer.checkpointer.save('model_best', iteration=self.trainer.iter)
                self.trainer.checkpointer.save(f'epoch_{math.ceil(step/period):03d}', iteration=self.trainer.iter)
                decision = dict(stop=stop, state=self.policy.state_dict())
            decision = comm.all_gather(decision)[0]
            self.policy.load_state_dict(decision['state'])
            if decision['stop']:
                raise TrainingConverged('Validation AP and epoch-average loss plateaued for five evaluations.')

    class SAFTrainer(Trainer):
        @classmethod
        def build_evaluator(cls, cfg, dataset_name, output_folder=None):
            return COCOEvaluator(dataset_name, tasks=('segm', 'bbox'),
                output_dir=output_folder or str(args.output / 'inference'), max_dets_per_image=100)

        @classmethod
        def build_optimizer(cls, cfg, model):
            optimizer = super().build_optimizer(cfg, model)
            if args.stage == 'pre':
                trunk_ids = {id(p) for name, p in model.named_parameters() if '.vit_backbone.' in name}
                for group in optimizer.param_groups:
                    if any(id(p) in trunk_ids for p in group['params']):
                        group['lr'] = settings['backbone_lr']
            return optimizer

    trainer = SAFTrainer(config)
    # Registers after native evaluation so _last_eval_results is current.
    trainer.register_hooks([JointSelection()])
    trainer.resume_or_load(resume=bool(args.resume))
    if comm.is_main_process():
        saved_config = config.clone()
        saved_config.defrost()
        saved_config.OUTPUT_DIR = '.'
        if args.resume or args.init:
            saved_config.MODEL.WEIGHTS = relative_path(args.resume or args.init, args.output)
        (args.output / 'config.yaml').write_text(saved_config.dump())
    try:
        trainer.train()
    except TrainingConverged as exc:
        if comm.is_main_process():
            print(str(exc))
    comm.synchronize()

def train(args, cfg):
    from detectron2.engine import launch
    launch(worker, args.gpus, num_machines=1, machine_rank=0, dist_url='auto', args=(args, cfg))
