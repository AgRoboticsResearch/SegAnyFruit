# VLM + SAM2.1 annotation

The pipeline has three steps: a task-aware VLM finds interior points; SAM2.1 delineates each point group; symmetric coverage suppression removes duplicate instances. The published fruit comparisons use Qwen-3.8-max and SAM2.1 Hiera base-plus.

## Prompts and strategies

- `original`: the original whole-fruit single-point prompt with normalized coordinates.
- `refined`: the geometric prompt asks for a tight whole-fruit box and one to three separated interior points. `--first-point` uses only its first point.
- `ensemble`: runs both prompts, retains one SAM candidate from each group, and merges their masks before duplicate suppression.

`--no-dedup` reproduces the baseline aggregation choice. The released default is the 62.49 strategy in supplementary Table S1, not the later exploratory all-candidate variant. Table S1 is a retrospective comparison of cached predictions on seven fruit tests.

The refined prompt prefers plain visible skin and avoids boundaries, stems, scars, highlights, and occluding leaves. Its box is returned for localization context; the SAM call receives only positive points. The image is EXIF-uprighted, resized to at most 1,280 pixels on the long side for the VLM, and encoded as JPEG. Coordinates use independently normalized 0–1000 axes and map back to original-size pixels for SAM.

SAM produces three candidates per group; the highest native predicted-quality candidate is retained. A monotone sigmoid supplies the saved ranking score. Duplicate removal requires intersection/area >0.9 for **each** mask, not IoU >0.9 and not one-sided containment. Empty masks are omitted. The annotation export retains all surviving instances; COCO evaluation applies maxDets=100 separately.

## Files and restart behavior

```text
outputs/annotations/
├── images/                  # upright images matching COCO coordinates
├── records/<image>_<hash>/  # VLM response caches and masks.json
├── annotations.coco.json
└── COMPLETE.json
```

Caches are identified by source-image hash, prompt text, and model name. No key is written into records. `--points-only` obtains/caches VLM points without loading SAM. Errors stop the command and are recorded; API failures are never converted into empty negative examples. Rerun after resolving an error to reuse successful point responses.

## Other tasks

`prompts/underwater.txt` localizes salient foreground instances according to scene context. Use it with `--prompt-file`. In the paper's transfer experiments, underwater Mid labels use VLM+SAM2.1; LIVECell and the final human transfer routes use SAM3. The generic fruit mask selector is not a substitute for a task's annotation policy.
