"""Three explicit training entry points share stage configuration and provenance."""
import argparse
import json
import os
from pathlib import Path
from saf.common import ROOT, read_json, write_json, sha256, relative_path

def main(model=None):
    p = argparse.ArgumentParser(description=__doc__)
    if model is None:
        p.add_argument('--model', choices=['rf_detr_xl', 'yolo26m_seg', 'dinov3_m2f'], required=True)
    p.add_argument('--stage', choices=['pre', 'mid', 'post'], required=True)
    p.add_argument('--init', type=Path, help='Previous-stage best or official initialization checkpoint.')
    p.add_argument('--resume', type=Path, help='Resume optimizer/state within this stage, rather than transfer weights.')
    p.add_argument('--data', type=Path, help='RF COCO directory or YOLO segmentation data.yaml.')
    p.add_argument('--train-json', type=Path)
    p.add_argument('--val-json', type=Path)
    p.add_argument('--image-root', type=Path, default=Path('.'))
    p.add_argument('--backbone-weights', type=Path, help='DINOv3-B/16 local safetensors.')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', type=int, default=8)
    p.add_argument('--batch-size', type=int, help='Global batch size; must divide GPU count.')
    p.add_argument('--epochs', type=int)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dry-run', action='store_true', help='Print resolved settings without loading models or contacting services.')
    args = p.parse_args()
    model = model or args.model
    recipe = read_json(ROOT / f'configs/training/{model}.json')
    cfg = {**recipe['common'], **recipe[args.stage]}
    if args.batch_size is not None:
        cfg['global_batch'] = args.batch_size
    if args.epochs is not None:
        cfg['epochs'] = args.epochs
    if args.gpus < 1 or cfg['global_batch'] % args.gpus:
        p.error('Global batch must be divisible by --gpus.')
    if cfg['epochs'] < 1 or cfg['global_batch'] < 1:
        p.error('Epoch and batch counts must be positive.')
    if args.resume and args.init:
        p.error('Use --resume for the same stage OR --init for a new stage.')
    print(json.dumps(dict(model=model, stage=args.stage, gpus=args.gpus, settings=cfg), indent=2))
    if args.dry_run:
        return
    for file in [args.init, args.resume, args.backbone_weights]:
        if file and not file.is_file():
            p.error(f'Missing checkpoint: {file}')
    if model == 'dinov3_m2f':
        if not all([args.train_json, args.val_json, args.backbone_weights]):
            p.error('DINO needs --train-json, --val-json and --backbone-weights.')
    elif not args.data or not args.data.exists():
        p.error('A valid --data path is required.')
    if not args.init and not args.resume and model != 'dinov3_m2f':
        p.error('Provide explicit --init or --resume weights.')
    if args.stage != 'pre' and not (args.init or args.resume):
        p.error('Mid/Post require the previous stage checkpoint.')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'saf_config.json'
    # Lightning re-executes this entry point for nonzero local DDP ranks.
    child_rank = int(os.environ.get('LOCAL_RANK', '0')) > 0
    if config_path.exists() and not args.resume and not child_rank:
        p.error('Output already contains a run. Use a new directory or --resume.')
    record = dict(model=model, stage=args.stage, settings=cfg,
        path_base='run_directory',
        arguments={k: relative_path(v, args.output) if isinstance(v, Path) else v for k, v in vars(args).items()},
        initialization_sha256=sha256(args.init or args.resume) if (args.init or args.resume) else None)
    if not child_rank:
        write_json(args.output / ('saf_resume_config.json' if args.resume else 'saf_config.json'), record)
    if model == 'rf_detr_xl':
        from saf.training.rf_detr import train
    elif model == 'yolo26m_seg':
        from saf.training.yolo import train
    else:
        from saf.training.dino.train import train
    train(args, cfg)

if __name__ == '__main__':
    main()
