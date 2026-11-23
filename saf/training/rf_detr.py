"""RF-DETR Seg-XL using the native Lightning trainer and EMA validation."""
from saf.training.policy import Plateau

def train(args, cfg):
    import pytorch_lightning as pl
    from rfdetr.config import RFDETRSegXLargeConfig, SegmentationTrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    class JointPlateau(pl.Callback):
        def __init__(self):
            self.policy = Plateau(cfg['patience'])

        def on_train_epoch_end(self, trainer, module):
            metrics = trainer.callback_metrics
            key = 'val/ema_segm_mAP_50_95'
            if key not in metrics or 'train/loss' not in metrics:
                raise RuntimeError(f'Expected EMA mask AP and epoch training loss; available: {list(metrics)}')
            _, stop = self.policy.update(float(metrics[key]), float(metrics['train/loss']))
            trainer.should_stop = trainer.should_stop or stop

        def state_dict(self):
            return self.policy.state_dict()

        def load_state_dict(self, state):
            self.policy.load_state_dict(state)

    pl.seed_everything(args.seed, workers=True)
    mc = RFDETRSegXLargeConfig(num_classes=1, resolution=624,
        pretrain_weights=str(args.init) if args.init else None)
    tc = SegmentationTrainConfig(dataset_dir=str(args.data), dataset_file='roboflow',
        output_dir=str(args.output), epochs=cfg['epochs'],
        batch_size=cfg['global_batch'] // args.gpus, grad_accum_steps=1,
        lr=cfg['lr'], lr_encoder=cfg['encoder_lr'], weight_decay=cfg['weight_decay'],
        clip_max_norm=0.1, use_ema=True, ema_decay=0.993, amp_dtype='bf16',
        early_stopping=False, checkpoint_interval=1, run_test=False,
        num_workers=args.workers, seed=args.seed, devices=args.gpus,
        strategy='ddp' if args.gpus > 1 else 'auto', accelerator='gpu',
        multi_scale=False, progress_bar='tqdm', train_log_sync_dist=True)
    module = RFDETRModelModule(mc, tc)
    data = RFDETRDataModule(mc, tc)
    trainer = build_trainer(tc, mc)
    # Keep this callback before native checkpoint hooks so the saved state
    # includes the current epoch's stopping decision (also supports RF 1.11).
    trainer.callbacks.insert(0, JointPlateau())
    trainer.fit(module, data, ckpt_path=str(args.resume) if args.resume else None)
