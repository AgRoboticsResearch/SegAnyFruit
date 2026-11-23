#!/usr/bin/env python3
"""Fetch pinned model sources into third_party; install only when explicitly requested."""
import argparse
from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['rf', 'yolo', 'sam2', 'dino'], required=True)
    parser.add_argument('--install', action='store_true', help='Install into the active Python environment.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    targets = {'rf': ['rf-detr'], 'yolo': ['ultralytics'], 'sam2': ['sam2'],
               'dino': ['detectron2', 'Mask2Former', 'dinov3']}[args.backend]
    pins = json.loads((ROOT / 'configs/backends.json').read_text())
    for name in targets:
        relative_dest = Path('third_party') / name
        dest = ROOT / relative_dest
        pin = pins[name]
        commands = []
        if not dest.exists():
            commands.append(['git', 'clone', pin['url'], str(relative_dest)])
        commands.append(['git', '-C', str(relative_dest), 'checkout', '--detach', pin['commit']])
        if args.install and name not in ['Mask2Former', 'dinov3']:
            commands.append([sys.executable, '-m', 'pip', 'install', '-e', str(relative_dest)])
        if args.install and name == 'Mask2Former':
            commands.append([sys.executable, '-m', 'pip', 'install', '-r', str(relative_dest / 'requirements.txt')])
        for command in commands:
            print(' '.join('python' if part == sys.executable else part for part in command), flush=True)
            if not args.dry_run:
                if command[:1] == ['git'] and 'checkout' in command and dest.exists():
                    dirty = subprocess.check_output(['git', '-C', str(dest), 'status', '--porcelain'], text=True)
                    if dirty.strip():
                        raise RuntimeError(f'Local changes in {relative_dest}; preserve them before changing revision.')
                subprocess.run(command, check=True, cwd=ROOT)
    if args.backend == 'dino':
        print('Build the Mask2Former CUDA operator as described in docs/installation.md.')

if __name__ == '__main__':
    main()
