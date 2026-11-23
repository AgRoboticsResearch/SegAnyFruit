"""Score saved COCO predictions with mask AP50:95/AP50, maxDets=100."""
import argparse
from pathlib import Path
from saf.common import read_json, write_json

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iou-type', choices=['segm', 'bbox'], default='segm')
    args = p.parse_args()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(args.gt))
    gt.dataset.setdefault('info', {})
    rows = read_json(args.predictions)
    if rows:
        pred = gt.loadRes(rows)
    else:
        pred = COCO()
        pred.dataset = dict(images=list(gt.imgs.values()), categories=list(gt.cats.values()), annotations=[])
        pred.createIndex()
    evaluator = COCOeval(gt, pred, args.iou_type)
    evaluator.params.maxDets = [1, 10, 100]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    write_json(args.output, dict(metric_type=args.iou_type, images=len(gt.imgs),
        AP_50_95=float(evaluator.stats[0])*100, AP_50=float(evaluator.stats[1])*100,
        AP_75=float(evaluator.stats[2])*100, maxDets=100))

if __name__ == '__main__':
    main()
