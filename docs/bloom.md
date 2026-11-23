# BLOOM: one reference, diverse fruit scenes

BLOOM combines species morphology, a target condition, preservation constraints, and a temporal schedule. The prompt bank has **20 single-condition variants**:

| Family | Conditions |
|---|---|
| Viewpoint (4) | top, low, left orbit, right orbit |
| Lighting (6) | sunny, overcast, rainy, blue hour, dusk, night |
| Scale (2) | fruit close-up, branch view |
| Density (3) | sparse, moderate, dense |
| Surface (2) | dry, wet |
| Maturity (3) | immature, ripe, mixed |

`configs/bloom_profiles.json` provides eight species profiles used in the visual examples. Add a new profile with `morphology`, `material`, `immature`, `middle`, `ripe`, and `stage_note` fields to define another fruit. Original prompt language is retained in the code; the English condition IDs are stable filenames.

Lighting requests preserve geometry and intrinsic fruit color. Density requests may change count and stem branching; maturity requests may change developmental shape, size, and color. The video transitions to a stable target condition. These are requested changes, not automatically verified labels.

## Settings

The default CLI uses **20 × 5-second clips**, sampled at **1 fps**: up to 100 candidates from one input. The paper's 320-reference experiment yielded 32,000 candidate frames and retained 31,308 after annotation/filtering. The later prompt illustrations use 4-second requests; select `--duration 4` for that setting. Four combined-condition prompts are available through `--include-combinations` and are not counted in the default 20.

The copied prompt implementation comes from the Seedance system-augmentation scripts. The release client defaults to `doubao-seedance-2-5-260628`, 720p, first-frame conditioning, no generated audio; `--model` exposes the provider model ID. Model ID and duration are stored in the plan, so different generation runs can be distinguished.

## Commands

1. `prepare`: copy the reference into the run directory and write prompts, seeds, and source hashes locally.
2. `run --dry-run`: inspect the selected jobs without contacting the service.
3. `run`: submit tasks sequentially and persist task IDs. Existing jobs are polled instead of resubmitted.
4. `extract`: sample PNG frames at 1 fps and write `frames.json` with source-group provenance.
5. Annotate the frames before adding them to Mid/Post data.

If submission times out after the request may have reached the provider, the job is marked `submit_unknown`; reconcile its task ID before continuing. Download URLs are used without forwarding the API authorization header.

The original image determines the aspect ratio. Every saved video is checked with ffprobe. Source and generated image files are kept separate. The generation command never changes source images.

Job source paths and extracted frame names are relative to the run directory. Keep `reference.<extension>`, `plan.json`, and the generated subdirectories together when moving a run. `prepare` checks an existing plan and reference checksum before reusing the directory.
