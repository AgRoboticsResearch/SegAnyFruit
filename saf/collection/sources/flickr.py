"""Flickr REST collection using an explicit user-provided API key."""
import io
import json
import os
import time
import requests
from PIL import Image
from saf.common import sha256, request_safely

def collect(queries, output, limit):
    key = os.environ.get('FLICKR_API_KEY')
    if not key:
        raise ValueError('Set FLICKR_API_KEY before collecting Flickr images.')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'sources.jsonl'
    seen = {str(json.loads(line)['id']) for line in manifest.read_text().splitlines()} if manifest.exists() else set()
    with requests.Session() as session, manifest.open('a', encoding='utf-8') as records:
        for query in queries:
            for page in range(1, 101):
                if len(seen) >= limit:
                    return
                response = request_safely(session, 'get', 'https://www.flickr.com/services/rest/',
                    service='Flickr search', params={
                    'method': 'flickr.photos.search', 'api_key': key, 'text': query,
                    'format': 'json', 'nojsoncallback': 1, 'media': 'photos',
                    'per_page': 100, 'page': page, 'extras': 'url_o,url_l,url_c,license,owner_name',
                    'license': '1,2,3,4,5,6,9,10'}, timeout=60)
                # Do not include request URLs (which contain the API key) in errors.
                if response.status_code != 200:
                    raise RuntimeError(f'Flickr HTTP {response.status_code}')
                payload = response.json()
                if payload.get('stat') != 'ok':
                    raise RuntimeError('Flickr rejected the request; check API credentials and quotas.')
                photos = payload['photos']['photo']
                if not photos:
                    break
                for photo in photos:
                    if photo['id'] in seen or len(seen) >= limit:
                        continue
                    url = next((photo[k] for k in ['url_o', 'url_l', 'url_c'] if k in photo), None)
                    if not url:
                        continue
                    download = request_safely(session, 'get', url, service='Flickr image download', timeout=60)
                    if download.status_code != 200:
                        continue
                    try:
                        im = Image.open(io.BytesIO(download.content))
                        im.verify()
                    except (OSError, ValueError):
                        continue
                    path = output / (photo['id'] + '.jpg')
                    Image.open(io.BytesIO(download.content)).convert('RGB').save(path, quality=95)
                    record = dict(id=photo['id'], source_url=url, owner=photo['owner'],
                        license=photo.get('license'), query=query, file=path.name, sha256=sha256(path))
                    records.write(json.dumps(record, ensure_ascii=False) + '\n')
                    records.flush()
                    seen.add(photo['id'])
                time.sleep(1)
