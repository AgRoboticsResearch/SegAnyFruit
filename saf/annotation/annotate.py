"""Task-aware VLM interior points followed by SAM2.1 instance segmentation."""
import argparse
import contextlib
import hashlib
import os
from pathlib import Path
from saf.common import ROOT, image_paths, encode_image, parse_json_response, read_json, write_json, sha256, relative_path, request_safely

def request_points(image, prompt, args):
    import requests
    key = os.environ.get('QWEN_API_KEY')
    base = os.environ.get('QWEN_BASE_URL')
    if not key or not base:
        raise ValueError('Set QWEN_API_KEY and QWEN_BASE_URL (OpenAI-compatible /v1 base URL).')
    response = request_safely(requests, 'post', base.rstrip('/') + '/chat/completions', service='VLM',
        headers={'Authorization': 'Bearer ' + key}, timeout=(20, 180),
        json={'model': args.model, 'temperature': 0, 'max_tokens': 8192,
              'messages': [{'role': 'user', 'content': [
                  {'type': 'text', 'text': prompt},
                  {'type': 'image_url', 'image_url': {'url': encode_image(image, 1280)}}]}]})
    if response.status_code != 200:
        raise RuntimeError(f'VLM HTTP {response.status_code}; response excluded from annotations.')
    return parse_json_response(response.json()['choices'][0]['message']['content'])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sam-checkpoint', type=Path)
    p.add_argument('--sam-config', default='configs/sam2.1/sam2.1_hiera_b+.yaml')
    p.add_argument('--model', default='qwen3.8-max')
    p.add_argument('--strategy', choices=['original', 'refined', 'ensemble'], default='ensemble')
    p.add_argument('--prompt-file', type=Path, help='Custom task prompt; replaces strategy prompts.')
    p.add_argument('--first-point', action='store_true')
    p.add_argument('--no-dedup', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--points-only', action='store_true')
    args = p.parse_args()
    paths = image_paths(args.input)
    if not paths:
        p.error('No images found.')
    names = ['original', 'refined'] if args.strategy == 'ensemble' else [args.strategy]
    prompts = {name: (ROOT / f'saf/annotation/prompts/{name}.txt').read_text() for name in names}
    if args.prompt_file:
        prompts = {'custom': args.prompt_file.read_text()}
    print(f'{len(paths)} images; {len(prompts)} VLM call(s)/image; strategy={args.strategy}')
    if args.dry_run:
        return
    from PIL import Image, ImageOps
    from saf.annotation.masks import point_groups, encode_candidate, deduplicate
    import numpy as np
    predictor = None
    if not args.points_only:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if not args.sam_checkpoint or not args.sam_checkpoint.is_file():
            p.error('--sam-checkpoint must point to SAM2.1 base-plus weights.')
        predictor = SAM2ImagePredictor(build_sam2(args.sam_config, str(args.sam_checkpoint), device=args.device))
    checkpoint_hash = sha256(args.sam_checkpoint) if predictor else None
    coco = {'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'fruit'}]}
    if args.prompt_file:
        coco['categories'][0]['name'] = 'target'
    errors = []
    for image_id, path in enumerate(paths, 1):
        digest = sha256(path)
        folder = args.output / 'records' / (path.stem + '_' + digest[:12])
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert('RGB')
            w, h = image.size
            rows = []
            if predictor:
                amp = torch.autocast('cuda', dtype=torch.bfloat16) if args.device.startswith('cuda') else contextlib.nullcontext()
            else:
                amp = contextlib.nullcontext()
            with amp:
                if predictor:
                    predictor.set_image(np.asarray(image))
                for name, prompt in prompts.items():
                    key = hashlib.sha256((digest + args.model + prompt).encode()).hexdigest()
                    cache = folder / f'{name}_{key[:16]}.json'
                    if cache.exists():
                        reply = read_json(cache)['response']
                    else:
                        reply = request_points(image, prompt, args)
                        point_groups(reply, w, h, args.first_point)  # Validate before caching.
                        write_json(cache, dict(image_sha256=digest, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), model=args.model, response=reply))
                    if predictor:
                        for coords in point_groups(reply, w, h, args.first_point):
                            with torch.inference_mode():
                                masks, scores, _ = predictor.predict(point_coords=coords,
                                    point_labels=np.ones(len(coords), dtype=np.int32), multimask_output=True)
                            best = int(np.argmax(scores))
                            row = encode_candidate(masks[best], scores[best], name)
                            if row:
                                rows.append(row)
            if args.points_only:
                continue
            if not args.no_dedup:
                rows = deduplicate(rows)
            write_json(folder / 'masks.json', dict(image_sha256=digest, sam_checkpoint_sha256=checkpoint_hash, instances=rows))
            # Save upright images so COCO coordinates always agree with pixels.
            upright = args.output / 'images' / (path.stem + '_' + digest[:12] + '.png')
            upright.parent.mkdir(parents=True, exist_ok=True)
            image.save(upright)
            coco['images'].append(dict(id=image_id, file_name=str(upright.relative_to(args.output)), width=w, height=h))
            for row in rows:
                coco['annotations'].append(dict(id=len(coco['annotations'])+1, image_id=image_id,
                    category_id=1, iscrowd=0, **row))
        except Exception as exc:
            errors.append(dict(file=relative_path(path, args.output), error=type(exc).__name__))
            write_json(args.output / 'errors.json', errors)
            # Stop on errors rather than fabricating empty-mask negative examples.
            raise
    if not args.points_only:
        write_json(args.output / 'annotations.coco.json', coco)
    write_json(args.output / 'COMPLETE.json', dict(images=len(paths), strategy=args.strategy, points_only=args.points_only))

if __name__ == '__main__':
    main()
