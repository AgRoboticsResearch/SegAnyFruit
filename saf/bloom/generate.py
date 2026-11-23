"""BLOOM: prepare prompts, submit Seedance jobs, and sample generated video frames."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import time
from saf.common import ROOT, encode_image, read_json, write_json, sha256, artifact_path, request_safely
from saf.bloom.prompt_bank import scenarios, prompt

def unwrap(value):
    while isinstance(value, dict):
        inner = next((value[k] for k in ('data', 'output', 'result') if isinstance(value.get(k), dict)), None)
        if inner is None:
            return value
        value = inner
    raise ValueError('Unexpected API response schema.')

def prepare(args):
    profiles = read_json(args.profiles)
    if args.species not in profiles:
        raise ValueError(f'Unknown species. Available profiles: {list(profiles)}')
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    choices = scenarios() if args.include_combinations else scenarios()[:20]
    source_hash = sha256(args.image)
    reference_name = 'reference' + args.image.suffix.lower()
    jobs = []
    for index, scenario in enumerate(choices):
        text = prompt(profiles[args.species], {}, scenario)
        if args.duration != 4:
            text = text.replace('生成4秒', f'生成{args.duration}秒').replace('2–4秒', f'2–{args.duration}秒')
        jobs.append(dict(id=scenario['id'], species=args.species, prompt=text, condition=scenario,
            seed=args.seed + index, duration=args.duration, source=reference_name,
            source_sha256=source_hash, split_group=source_hash))
    plan = dict(model=args.model, jobs=jobs, annotation_status='unannotated',
        frame_rate=1, source_group=source_hash, condition_count=len(jobs),
        path_base='output_directory')
    target = args.output / 'plan.json'
    if target.exists() and read_json(target) != plan:
        raise ValueError('This output already has a different plan. Choose a new output directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    reference = args.output / reference_name
    if reference.exists():
        if sha256(reference) != source_hash:
            raise ValueError('The stored reference differs from the requested image.')
    else:
        shutil.copyfile(args.image, reference)
    write_json(target, plan)
    for job in jobs:
        p = args.output / 'prompts' / (job['id'] + '.txt')
        p.parent.mkdir(exist_ok=True)
        p.write_text(job['prompt'])
    print(f'Prepared {len(jobs)} conditions, {args.duration}s each. No API calls made.')

def run(args):
    import requests
    from PIL import Image
    plan = read_json(args.output / 'plan.json')
    jobs = plan['jobs'][:args.limit] if args.limit else plan['jobs']
    if args.dry_run:
        print(json.dumps(dict(model=plan['model'], jobs=len(jobs), conditions=[j['id'] for j in jobs]), indent=2))
        return
    key, endpoint = os.environ.get('SEEDANCE_API_KEY'), os.environ.get('SEEDANCE_TASKS_URL')
    if not key or not endpoint:
        raise ValueError('Set SEEDANCE_API_KEY and SEEDANCE_TASKS_URL to your task endpoint.')
    headers = {'Authorization': 'Bearer ' + key}
    for job in jobs:
        folder = args.output / 'jobs' / job['id']
        state_path = folder / 'state.json'
        state = read_json(state_path) if state_path.exists() else {}
        dest = folder / 'video.mp4'
        if state.get('status') == 'downloaded' and dest.is_file():
            continue
        if state.get('status') in ('submitting', 'submit_unknown'):
            raise RuntimeError(f'{job["id"]}: submission outcome unknown; reconcile the task ID before retrying.')
        if state.get('status') in ('failed', 'cancelled', 'expired', 'rejected'):
            raise RuntimeError(f'{job["id"]}: recorded provider failure; see state.json.')
        if not state.get('task_id'):
            source = artifact_path(args.output, job['source'])
            if sha256(source) != job['source_sha256']:
                raise ValueError('The stored reference checksum does not match the plan.')
            with Image.open(source) as image:
                image_url = encode_image(image, 2000)
            payload = dict(model=plan['model'], duration=job['duration'], resolution='720p',
                generate_audio=False, watermark=False, seed=job['seed'], content=[
                    {'type': 'text', 'text': job['prompt']},
                    {'type': 'image_url', 'image_url': {'url': image_url}, 'role': 'first_frame'}])
            state = dict(status='submitting', source_sha256=job['source_sha256'], seed=job['seed'])
            write_json(state_path, state)
            try:
                response = requests.post(endpoint, headers=headers, json=payload, timeout=(20, 180))
            except requests.RequestException:
                state['status'] = 'submit_unknown'
                write_json(state_path, state)
                raise RuntimeError('Submission connection interrupted; task may exist. Do not resubmit blindly.') from None
            if not response.ok:
                state.update(status='rejected', http_status=response.status_code)
                write_json(state_path, state)
                raise RuntimeError(f'Seedance rejected submission: HTTP {response.status_code}')
            result = unwrap(response.json())
            state['task_id'] = result.get('id') or result.get('task_id')
            if not state['task_id']:
                state['status'] = 'submit_unknown'
                write_json(state_path, state)
                raise RuntimeError('Task ID absent; inspect your provider response schema.')
            state['status'] = 'queued'
            write_json(state_path, state)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            response = request_safely(requests, 'get', endpoint.rstrip('/') + '/' + state['task_id'],
                service='Seedance task query', headers=headers, timeout=(20, 60))
            if not response.ok:
                raise RuntimeError(f'Task query HTTP {response.status_code}; stored task ID allows resuming.')
            result = unwrap(response.json())
            state['status'] = result.get('status', 'unknown')
            write_json(state_path, state)
            if state['status'] in ('failed', 'cancelled', 'expired'):
                raise RuntimeError(f'Task {state["task_id"]}: {state["status"]}')
            if state['status'] in ('succeeded', 'completed'):
                url = result.get('content', {}).get('video_url') or result.get('video_url')
                if not url:
                    raise RuntimeError('Succeeded task has no video_url.')
                # Signed media URLs do not need the API Authorization header.
                with request_safely(requests, 'get', url, service='Video download',
                                   stream=True, timeout=(20, 180)) as download:
                    if not download.ok:
                        raise RuntimeError(f'Video download HTTP {download.status_code}')
                    temp = folder / 'video.partial.mp4'
                    with temp.open('wb') as stream:
                        for block in download.iter_content(1 << 20):
                            stream.write(block)
                subprocess.run(['ffprobe', '-v', 'error', str(temp)], check=True)
                temp.replace(dest)
                state.update(status='downloaded', video_sha256=sha256(dest))
                write_json(state_path, state)
                break
            time.sleep(10)
        else:
            raise TimeoutError('Polling timed out; rerun to resume the existing task ID.')
    print(f'Finished {len(jobs)} requested video jobs.')

def extract(args):
    plan = read_json(args.output / 'plan.json')
    frames = []
    for job in plan['jobs']:
        video = args.output / 'jobs' / job['id'] / 'video.mp4'
        if not video.exists():
            raise FileNotFoundError(f'Missing video: {video}')
        dest = args.output / 'frames' / job['id']
        dest.mkdir(parents=True, exist_ok=True)
        existing = list(dest.glob('*.png'))
        if existing:
            raise FileExistsError(f'Frames already exist in {dest}; use a fresh extraction directory.')
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', 'fps=1',
            '-frames:v', str(job['duration']), str(dest / '%04d.png')], check=True)
        for frame in sorted(dest.glob('*.png')):
            frames.append(dict(image=frame.relative_to(args.output).as_posix(), condition=job['id'], split_group=job['split_group'],
                annotation_status='requires_new_instance_masks', sha256=sha256(frame)))
    write_json(args.output / 'frames.json', frames)
    print(f'Extracted {len(frames)} candidate frames; annotate them before training.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Write prompts and a plan without network calls.')
    prep.add_argument('--image', type=Path, required=True)
    prep.add_argument('--species', required=True)
    prep.add_argument('--profiles', type=Path, default=ROOT / 'configs/bloom_profiles.json')
    prep.add_argument('--duration', type=int, choices=[4, 5], default=5)
    prep.add_argument('--model', default='doubao-seedance-2-5-260628')
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--include-combinations', action='store_true')
    submit = sub.add_parser('run')
    submit.add_argument('--dry-run', action='store_true')
    submit.add_argument('--limit', type=int)
    submit.add_argument('--timeout', type=int, default=3600)
    sub.add_parser('extract')
    for command in sub.choices.values():
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'extract': extract}[args.command](args)

if __name__ == '__main__':
    main()
