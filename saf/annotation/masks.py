"""Point normalization, SAM candidate selection, and symmetric mask deduplication."""
import math
import numpy as np
from pycocotools import mask as mask_utils

def point_groups(response, width, height, first_point=False):
    if not isinstance(response, dict) or not ({'instances', 'points'} & response.keys()):
        raise ValueError('Expected a JSON object containing instances or points.')
    if width < 1 or height < 1:
        raise ValueError('Image dimensions must be positive.')
    groups = response.get('instances')
    if groups is None:
        groups = [{'points': [p]} for p in response.get('points', [])]
    result = []
    for group in groups:
        points = group['points'][:1 if first_point else 3]
        converted = []
        for point in points:
            x, y = (point['x'], point['y']) if isinstance(point, dict) else point
            if not (math.isfinite(float(x)) and math.isfinite(float(y)) and 0 <= x <= 1000 and 0 <= y <= 1000):
                raise ValueError('VLM coordinates must be finite and in [0, 1000].')
            converted.append([min(width - 1, float(x) * width / 1000),
                              min(height - 1, float(y) * height / 1000)])
        if converted:
            result.append(np.asarray(converted, dtype=np.float32))
    return result

def encode_candidate(mask, quality, prompt_name):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    area = int(mask_utils.area(rle))
    if not area:
        return None
    bbox = mask_utils.toBbox(rle).tolist()
    rle['counts'] = rle['counts'].decode('ascii')
    # Historical scorer: monotone sigmoid of SAM's predicted quality.
    score = 1 / (1 + math.exp(-max(-80., min(80., float(quality)))))
    return dict(segmentation=rle, area=area, bbox=bbox, score=score,
                sam_quality=float(quality), prompt=prompt_name)

def deduplicate(rows, coverage=0.9):
    """Drop lower-quality masks only when intersection covers >90% of BOTH masks."""
    kept, decoded = [], []
    for row in sorted(rows, key=lambda x: -x['score']):
        mask = mask_utils.decode(row['segmentation']).astype(bool)
        area = int(mask.sum())
        if any((intersection := np.count_nonzero(mask & other)) > coverage * area
               and intersection > coverage * other.sum() for other in decoded):
            continue
        kept.append(row)
        decoded.append(mask)
    return kept
