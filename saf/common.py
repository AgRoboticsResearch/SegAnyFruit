"""Shared file, image and JSON utilities."""
from pathlib import Path
import base64
import hashlib
import io
import json
import os

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

def relative_path(path, base):
    """Serialize a file location relative to its containing run directory."""
    return Path(os.path.relpath(Path(path).absolute(), Path(base).absolute())).as_posix()

def artifact_path(base, relative):
    """Resolve a portable artifact name within a run directory."""
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Artifact paths must be relative to the run directory.')
    return Path(base) / relative

def request_safely(client, method, url, *, service, **kwargs):
    """Keep credentials and signed URLs out of connection-error messages."""
    import requests
    try:
        return getattr(client, method)(url, **kwargs)
    except requests.RequestException:
        raise RuntimeError(f'{service} connection failed; request details omitted.') from None

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def image_paths(path):
    path = Path(path)
    candidates = [path] if path.is_file() else sorted(path.rglob('*'))
    return [p for p in candidates if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()]

def encode_image(image, max_edge=1280):
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image).convert('RGB')
    image.thumbnail((max_edge, max_edge))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=95)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')

def parse_json_response(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return json.loads(text)
