"""Create a single-category RF-DETR COCO layout while preserving instance masks."""
import argparse
import hashlib
from pathlib import Path
import shutil
from saf.common import read_json, write_json, relative_path

def export(annotation, image_root, destination, limit, seed, copy):
    coco = read_json(annotation)
    images = coco['images']
    if limit:
        images = sorted(images, key=lambda x: hashlib.sha256(f'{seed}:{x["file_name"]}'.encode()).digest())[:limit]
    ids = {image['id'] for image in images}
    destination.mkdir(parents=True, exist_ok=True)
    rows, original_paths = [], set()
    for image in images:
        source = (image_root / image['file_name']).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        name = f'{image["id"]}_{source.name}'
        target = destination / name
        if target.exists():
            raise FileExistsError(target)
        if copy:
            shutil.copy2(source, target)
        else:
            target.symlink_to(relative_path(source, target.parent))
        rows.append(dict(image, file_name=name))
        original_paths.add(source)
    masks = [dict(a, category_id=1) for a in coco['annotations'] if a['image_id'] in ids]
    if any(not a.get('segmentation') for a in masks):
        raise ValueError('Every annotation must have an instance mask.')
    write_json(destination / '_annotations.coco.json', dict(images=rows, annotations=masks,
        categories=[dict(id=1, name='fruit', supercategory='fruit')]))
    return original_paths

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for split in ['train', 'val']:
        p.add_argument(f'--{split}-json', type=Path, required=True)
        p.add_argument(f'--{split}-images', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-train-images', type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--copy-images', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new output directory.')
    train = export(args.train_json, args.train_images, args.output/'train', args.max_train_images, args.seed, args.copy_images)
    val = export(args.val_json, args.val_images, args.output/'valid', None, args.seed, args.copy_images)
    if train & val:
        raise ValueError('Train/validation share image paths. Correct the split before training.')
    write_json(args.output/'layout.json', dict(train=len(train), val=len(val), mask_format='original COCO polygons/RLE preserved'))

if __name__ == '__main__':
    main()
