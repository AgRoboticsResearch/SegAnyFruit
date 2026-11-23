"""YOLO26m-seg with mask-AP checkpoint selection and joint AP/loss stopping."""
def train(args, cfg):
    from ultralytics import YOLO
    from saf.training.yolo_trainer import MaskAPTrainer
    model = YOLO(str(args.resume or args.init))
    decay = cfg['nominal_weight_decay']
    if args.stage != 'post':
        # Native Ultralytics scales nominal decay by batch*accumulation/nbs.
        # Pre/Mid use an effective AdamW decay of 5e-4 in the paper recipe.
        accumulation = max(round(64 / cfg['global_batch']), 1)
        decay *= 64 / (cfg['global_batch'] * accumulation)
    model.train(trainer=MaskAPTrainer, data=str(args.data.resolve()),
        device=list(range(args.gpus)), batch=cfg['global_batch'], imgsz=cfg['resolution'],
        epochs=cfg['epochs'], optimizer=cfg['optimizer'], lr0=cfg['lr'],
        weight_decay=decay, momentum=0.9, nbs=64,
        patience=0, save_period=1, amp=True, workers=args.workers, seed=args.seed,
        project=str(args.output.parent), name=args.output.name, exist_ok=True,
        resume=str(args.resume) if args.resume else False, plots=False)
