#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect GBIF occurrence photographs using search or authenticated bulk downloads."""

import os
import sys
import json
import time
import shutil
import logging
import argparse
import hashlib
import re
import csv
import io
import zipfile
from base64 import b64encode
from datetime import date
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests as _requests

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import imagehash
except ImportError:
    imagehash = None


# ============================================================================

# ============================================================================

API_BASE = "https://api.gbif.org/v1"


DEFAULT_TAXON_NAME = "Fragaria"


SEARCH_LIMIT = 300       
DEFAULT_MAX_NUM = 5000
MAX_RETRIES = 3
RATE_429_PAUSE = 65      
MIN_REQUEST_INTERVAL = 1.05  


DOWNLOAD_TIMEOUT = 30
DOWNLOAD_THREADS = 5
DOWNLOAD_POLL_INTERVAL = 30  


PROGRESS_FILE = "gbif_progress.json"
HASH_FILE = "seen_hashes.json"
METADATA_FILE = "metadata.jsonl"
STATS_FILE = "download_stats.json"
DOWNLOAD_REQUESTS_FILE = "download_requests.json"
LOG_FILE = "crawl_gbif_log.txt"

USER_AGENT = "SAF-GBIFCrawler/1.0 (fruit image research)"


# ============================================================================

# ============================================================================

def setup_logger(output_dir: str) -> logging.Logger:
    """Configure console and file logging."""
    logger = logging.getLogger("GBIFCrawler")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)-7s %(message)s", datefmt="%H:%M:%S"
    ))
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(output_dir, LOG_FILE), encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "[%(asctime)s] %(levelname)-7s [%(funcName)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(fh)
    return logger


def load_json(filepath: str):
    """Load saved JSON, returning an empty mapping when unavailable."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def save_json(filepath: str, data) -> None:
    """Write JSON atomically."""
    tmp = filepath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    shutil.move(tmp, filepath)


def append_jsonl(filepath: str, record: dict) -> None:
    """Append one metadata record as JSONL."""
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def taxon_name_to_dirname(name: str) -> str:
    """Convert a scientific name to a safe directory name."""
    if not name:
        return "Fragaria"
    name = name.strip().replace(" ", "_").replace("×", "x")
    name = re.sub(r'[<>:"/\\|?*]', '', name)
    return name or "Unknown"


def compute_phash(image_path: str) -> Optional[str]:
    """Compute the perceptual image hash."""
    if Image is None or imagehash is None:
        return None
    try:
        img = Image.open(image_path)
        img.verify()
        img = Image.open(image_path)
        return str(imagehash.phash(img))
    except Exception:
        return None


def validate_image(image_path: str, logger: logging.Logger) -> bool:
    """Check that Pillow can decode the downloaded image."""
    if Image is None:
        return True
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception as e:
        logger.debug(f"无效图片: {image_path} ({e})")
        try:
            os.remove(image_path)
        except OSError:
            pass
        return False


def upgrade_inat_url(url: str) -> str:
    """Request the original-size iNaturalist photograph."""
    for size in ["square", "small", "medium", "large", "thumb"]:
        if f"/{size}." in url:
            return url.replace(f"/{size}.", "/original.")
    return url


# ============================================================================

# ============================================================================

class GBIFClient:
    """GBIF client with request pacing, retries, and optional authentication."""

    def __init__(
        self,
        logger: logging.Logger,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.logger = logger
        self.session = _requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        })
        self._last_request = 0.0
        self._username = username
        self._password = password

    def _rate_wait(self) -> None:
        """Wait until the minimum request interval has elapsed."""
        elapsed = time.time() - self._last_request
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)
        self._last_request = time.time()

    def get(self, endpoint: str, params: dict = None) -> Optional[dict]:
        """Issue a GET request with retries and HTTP 429 handling."""
        url = f"{API_BASE}{endpoint}"
        for attempt in range(1, MAX_RETRIES + 1):
            self._rate_wait()
            try:
                resp = self.session.get(url, params=params, timeout=60)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    self.logger.warning(f"429 速率限制，暂停 {RATE_429_PAUSE} 秒...")
                    time.sleep(RATE_429_PAUSE)
                    continue
                else:
                    self.logger.warning(
                        f"API {resp.status_code} (第 {attempt}/{MAX_RETRIES} 次): "
                        f"{resp.text[:200]}"
                    )
            except _requests.RequestException as e:
                self.logger.warning(f"请求异常 (第 {attempt}/{MAX_RETRIES} 次): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 3)
        return None

    def post_auth(self, endpoint: str, json_data: dict) -> Optional[_requests.Response]:
        """Issue an authenticated POST request."""
        if not self._username or not self._password:
            self.logger.error("Set GBIF_USERNAME and GBIF_PASSWORD for authenticated downloads.")
            return None
        url = f"{API_BASE}{endpoint}"
        auth = (self._username, self._password)
        for attempt in range(1, MAX_RETRIES + 1):
            self._rate_wait()
            try:
                resp = self.session.post(
                    url, json=json_data, auth=auth, timeout=30,
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code in (200, 201):
                    return resp
                elif resp.status_code == 429:
                    self.logger.warning(f"429，暂停 {RATE_429_PAUSE} 秒...")
                    time.sleep(RATE_429_PAUSE)
                    continue
                else:
                    self.logger.warning(
                        f"POST HTTP {resp.status_code} (attempt {attempt}/{MAX_RETRIES}); response details omitted."
                    )
            except _requests.RequestException:
                self.logger.warning(f"POST connection failed (attempt {attempt}/{MAX_RETRIES}); request details omitted.")
            if attempt < MAX_RETRIES:
                time.sleep(attempt * 3)
        return None

    def download_file(self, url: str, save_path: str) -> bool:
        """Download an image or archive."""
        for attempt in range(MAX_RETRIES):
            try:
                resp = self.session.get(url, timeout=DOWNLOAD_TIMEOUT, stream=True)
                if resp.status_code == 200:
                    with open(save_path, "wb") as f:
                        for chunk in resp.iter_content(8192):
                            f.write(chunk)
                    if os.path.getsize(save_path) > 512:
                        return True
                    os.remove(save_path)
                    return False
                elif resp.status_code in (403, 404, 410):
                    return False
            except _requests.RequestException:
                pass
            if attempt < MAX_RETRIES - 1:
                time.sleep(1)
        return False


# ============================================================================

# ============================================================================

def resolve_taxon_key(client: GBIFClient, name: str) -> Optional[int]:
    """Resolve a scientific name to a GBIF taxon key."""
    client.logger.info(f"查询分类: \"{name}\"...")
    data = client.get("/species/match", {"name": name})
    if not data:
        return None
    key = data.get("usageKey")
    sn = data.get("scientificName", "?")
    rank = data.get("rank", "?")
    client.logger.info(f"找到: {sn} (taxonKey={key}, rank={rank})")
    return key


def crawl_search_mode(
    client: GBIFClient,
    taxon_key: int,
    output_dir: str,
    max_num: int,
    country: Optional[str],
    exclude_inat: bool,
    logger: logging.Logger,
) -> None:
    """Collect occurrence photographs through the paginated search API."""
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    
    progress_path = os.path.join(output_dir, PROGRESS_FILE)
    hash_path = os.path.join(output_dir, HASH_FILE)
    metadata_path = os.path.join(output_dir, METADATA_FILE)

    progress = load_json(progress_path)
    seen_hashes = load_json(hash_path)

    
    start_offset = progress.get("offset", 0)
    total_downloaded = progress.get("total_downloaded", 0)
    processed_ids: set = set(progress.get("processed_gbif_ids", []))

    
    if progress.get("taxon_key") and progress["taxon_key"] != taxon_key:
        logger.warning(f"taxonKey 变更 ({progress['taxon_key']} → {taxon_key})，重置进度")
        start_offset = 0
        total_downloaded = 0
        processed_ids = set()

    logger.info(f"断点续爬: offset={start_offset}, 已下载 {total_downloaded} 张")

    if exclude_inat:
        logger.info("已启用 --exclude_inat: 跳过 iNaturalist 来源记录")

    
    stats = {
        "taxon_key": taxon_key,
        "photos_downloaded": 0,
        "photos_failed": 0,
        "photos_duplicate": 0,
        "photos_skipped_inat": 0,
        "species_count": {},
    }

    offset = start_offset
    total_count = None  

    while total_downloaded < max_num:
        
        remaining = max_num - total_downloaded
        page_limit = min(SEARCH_LIMIT, max(remaining * 2, 20))  
        params = {
            "taxonKey": taxon_key,
            "mediaType": "StillImage",
            "limit": page_limit,
            "offset": offset,
        }
        if country:
            params["country"] = country

        data = client.get("/occurrence/search", params)
        if data is None:
            logger.error("API 请求失败，停止")
            break

        if total_count is None:
            total_count = data.get("count", 0)
            logger.info(f"共 {total_count:,} 条带图片的记录")

        results = data.get("results", [])
        end_of_records = data.get("endOfRecords", True)

        if not results:
            logger.info("没有更多结果")
            break

        count_str = f"{total_count:,}" if total_count else "?"
        logger.info(
            f"[offset {offset}/{count_str}] "
            f"已下载 {total_downloaded}/{max_num} 张 | 本页 {len(results)} 条"
        )

        
        page_photos_to_dl = []  # (url, save_path, meta_record)

        for occ in results:
            if total_downloaded + len(page_photos_to_dl) >= max_num:
                break

            gbif_id = str(occ.get("gbifID", ""))
            if not gbif_id or gbif_id in processed_ids:
                continue

            
            dataset_name = occ.get("datasetName", "")
            media_list = occ.get("media", [])
            publisher_name = ""
            if media_list:
                publisher_name = media_list[0].get("publisher", "")

            is_inat = (
                "iNaturalist" in dataset_name
                or "iNaturalist" in publisher_name
            )
            if exclude_inat and is_inat:
                stats["photos_skipped_inat"] += 1
                processed_ids.add(gbif_id)
                continue

            species = occ.get("species") or occ.get("genus") or "Fragaria"
            species_dir = taxon_name_to_dirname(species)
            save_dir = os.path.join(images_dir, species_dir)
            os.makedirs(save_dir, exist_ok=True)

            
            meta = {
                "gbifID": int(gbif_id) if gbif_id.isdigit() else gbif_id,
                "species": species,
                "taxonKey": occ.get("taxonKey"),
                "country": occ.get("country", ""),
                "decimalLatitude": occ.get("decimalLatitude"),
                "decimalLongitude": occ.get("decimalLongitude"),
                "eventDate": occ.get("eventDate", ""),
                "license": occ.get("license", ""),
                "publisher": publisher_name,
                "is_inat_source": is_inat,
                "photos": [],
            }

            
            still_images = [m for m in media_list if m.get("type") == "StillImage"]
            if not still_images:
                still_images = media_list  # fallback

            for img_idx, media in enumerate(still_images):
                if total_downloaded + len(page_photos_to_dl) >= max_num:
                    break

                img_url = media.get("identifier", "")
                if not img_url:
                    continue

                
                if "inaturalist" in img_url:
                    img_url = upgrade_inat_url(img_url)

                fname = f"gbif_{gbif_id}_{img_idx}.jpg"
                fpath = os.path.join(save_dir, fname)

                meta["photos"].append({
                    "url": img_url,
                    "local_path": os.path.join("images", species_dir, fname),
                    "format": media.get("format", "image/jpeg"),
                    "license": media.get("license", ""),
                })

                page_photos_to_dl.append((img_url, fpath, meta, gbif_id))

            processed_ids.add(gbif_id)

        
        if page_photos_to_dl:
            page_ok = 0
            written_metas = set()  

            with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as executor:
                futures = {
                    executor.submit(client.download_file, url, path): (url, path, meta, gid)
                    for url, path, meta, gid in page_photos_to_dl
                }
                for future in as_completed(futures):
                    url, path, meta, gid = futures[future]
                    try:
                        ok = future.result()
                    except Exception:
                        ok = False

                    if not ok:
                        stats["photos_failed"] += 1
                        continue

                    
                    if not validate_image(path, logger):
                        stats["photos_failed"] += 1
                        continue

                    
                    h = compute_phash(path)
                    if h and h in seen_hashes:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                        stats["photos_duplicate"] += 1
                        continue
                    if h:
                        seen_hashes[h] = path

                    total_downloaded += 1
                    page_ok += 1

                    
                    sp = meta.get("species", "Unknown")
                    stats["species_count"][sp] = stats["species_count"].get(sp, 0) + 1

                    
                    if gid not in written_metas:
                        append_jsonl(metadata_path, meta)
                        written_metas.add(gid)

            if page_ok:
                logger.info(f"  本页下载成功 {page_ok} 张 (累计 {total_downloaded})")

        
        offset += page_limit
        progress = {
            "taxon_key": taxon_key,
            "offset": offset,
            "total_downloaded": total_downloaded,
            "processed_gbif_ids": list(processed_ids),
        }
        save_json(progress_path, progress)
        save_json(hash_path, seen_hashes)

        if end_of_records:
            logger.info("已到达搜索结果末尾")
            break

    
    stats["photos_downloaded"] = total_downloaded
    save_json(os.path.join(output_dir, STATS_FILE), stats)

    
    logger.info(f"\n{'=' * 60}")
    logger.info("Search API 爬取完成！统计：")
    logger.info(f"{'=' * 60}")
    logger.info(f"  taxonKey:       {taxon_key}")
    logger.info(f"  总记录数:       {total_count:,}" if total_count else "  总记录数:       ?")
    logger.info(f"  下载图片:       {total_downloaded}")
    logger.info(f"  下载失败:       {stats['photos_failed']}")
    logger.info(f"  内容重复:       {stats['photos_duplicate']}")
    if exclude_inat:
        logger.info(f"  跳过(iNat):     {stats['photos_skipped_inat']}")
    logger.info(f"  物种分布:")
    for sp, cnt in sorted(stats["species_count"].items(), key=lambda x: -x[1]):
        logger.info(f"    {sp:30s}  {cnt:6d} 张")
    logger.info(f"{'=' * 60}")


# ============================================================================

# ============================================================================

def submit_download(
    client: GBIFClient,
    taxon_key: int,
    country: Optional[str],
    logger: logging.Logger,
) -> Optional[str]:
    """Submit a GBIF bulk-download request and return its download key."""
    predicates = [
        {"type": "equals", "key": "TAXON_KEY", "value": str(taxon_key)},
        {"type": "equals", "key": "MEDIA_TYPE", "value": "StillImage"},
    ]
    if country:
        predicates.append({"type": "equals", "key": "COUNTRY", "value": country})

    payload = {
        "creator": client._username,
        "notification_address": [],
        "sendNotification": False,
        "format": "SIMPLE_CSV",
        "predicate": {
            "type": "and",
            "predicates": predicates,
        } if len(predicates) > 1 else predicates[0],
    }

    logger.info("提交 Download 请求...")
    resp = client.post_auth("/occurrence/download/request", payload)
    if resp is None:
        logger.error("提交 Download 请求失败")
        return None

    download_key = resp.text.strip().strip('"')
    logger.info(f"Download 请求已提交: key={download_key}")
    return download_key


def poll_download_status(
    client: GBIFClient,
    download_key: str,
    logger: logging.Logger,
) -> Optional[dict]:
    """Poll a GBIF bulk-download request until it finishes."""
    while True:
        data = client.get(f"/occurrence/download/{download_key}")
        if data is None:
            logger.warning("查询状态失败，30 秒后重试...")
            time.sleep(DOWNLOAD_POLL_INTERVAL)
            continue

        status = data.get("status", "UNKNOWN")
        total = data.get("totalRecords", 0)
        link = data.get("downloadLink", "")

        logger.info(f"Download 状态: {status} (records={total:,})")

        if status == "SUCCEEDED":
            return data
        elif status in ("FAILED", "CANCELLED", "KILLED"):
            logger.error(f"Download 失败: status={status}")
            return None
        else:
            logger.info(f"等待 {DOWNLOAD_POLL_INTERVAL} 秒后再查询...")
            time.sleep(DOWNLOAD_POLL_INTERVAL)


def crawl_download_mode(
    client: GBIFClient,
    taxon_key: int,
    output_dir: str,
    max_num: int,
    country: Optional[str],
    exclude_inat: bool,
    logger: logging.Logger,
    existing_download_key: Optional[str] = None,
) -> None:
    """Download photographs from a GBIF bulk occurrence export."""
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    hash_path = os.path.join(output_dir, HASH_FILE)
    metadata_path = os.path.join(output_dir, METADATA_FILE)
    dl_req_path = os.path.join(output_dir, DOWNLOAD_REQUESTS_FILE)

    seen_hashes = load_json(hash_path)
    dl_requests = load_json(dl_req_path)
    if not isinstance(dl_requests, dict):
        dl_requests = {"requests": []}
    if "requests" not in dl_requests:
        dl_requests["requests"] = []

    
    if existing_download_key:
        download_key = existing_download_key
        logger.info(f"使用已有 Download Key: {download_key}")
    else:
        download_key = submit_download(client, taxon_key, country, logger)
        if not download_key:
            return
        dl_requests["requests"].append({
            "key": download_key,
            "taxon_key": taxon_key,
            "country": country,
            "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        save_json(dl_req_path, dl_requests)

    
    dl_info = poll_download_status(client, download_key, logger)
    if not dl_info:
        return

    download_link = dl_info.get("downloadLink", "")
    if not download_link:
        logger.error("无下载链接")
        return

    
    zip_path = os.path.join(output_dir, f"download_{download_key}.zip")
    if not os.path.exists(zip_path):
        logger.info(f"下载 ZIP: {download_link}")
        ok = client.download_file(download_link, zip_path)
        if not ok:
            logger.error("ZIP 下载失败")
            return
        logger.info(f"ZIP 已保存: {zip_path} ({os.path.getsize(zip_path) / 1024 / 1024:.1f} MB)")

    
    logger.info("解析 CSV 中的图片 URL...")
    photo_tasks = []  # (url, species, gbif_id, idx)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_files = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_files:
                logger.error("ZIP 中未找到 CSV 文件")
                return
            with zf.open(csv_files[0]) as csvf:
                reader = csv.DictReader(io.TextIOWrapper(csvf, encoding="utf-8"), delimiter="\t")
                seen_gbif = set()
                for row in reader:
                    if len(photo_tasks) >= max_num:
                        break
                    gbif_id = row.get("gbifID", "")
                    if gbif_id in seen_gbif:
                        continue
                    seen_gbif.add(gbif_id)

                    
                    if exclude_inat and "iNaturalist" in row.get("datasetName", ""):
                        continue

                    media_url = row.get("mediaType", "")  
                    
                    
                    species = row.get("species") or row.get("genus") or "Fragaria"
                    photo_tasks.append((species, gbif_id, row))

    except zipfile.BadZipFile:
        logger.error("ZIP 文件损坏")
        return

    logger.info(f"CSV 中找到 {len(photo_tasks)} 条记录")

    
    
    
    total_downloaded = 0
    stats = {"photos_downloaded": 0, "photos_failed": 0, "species_count": {}}

    for i, (species, gbif_id, row) in enumerate(photo_tasks):
        if total_downloaded >= max_num:
            break

        
        occ_data = client.get(f"/occurrence/{gbif_id}")
        if not occ_data:
            continue

        media_list = occ_data.get("media", [])
        species_dir = taxon_name_to_dirname(species)
        save_dir = os.path.join(images_dir, species_dir)
        os.makedirs(save_dir, exist_ok=True)

        for img_idx, media in enumerate(media_list):
            if total_downloaded >= max_num:
                break
            if media.get("type") != "StillImage":
                continue

            img_url = media.get("identifier", "")
            if not img_url:
                continue
            if "inaturalist" in img_url:
                img_url = upgrade_inat_url(img_url)

            fname = f"gbif_{gbif_id}_{img_idx}.jpg"
            fpath = os.path.join(save_dir, fname)

            if client.download_file(img_url, fpath):
                if validate_image(fpath, logger):
                    h = compute_phash(fpath)
                    if h and h in seen_hashes:
                        try:
                            os.remove(fpath)
                        except OSError:
                            pass
                        continue
                    if h:
                        seen_hashes[h] = fpath
                    total_downloaded += 1
                    stats["species_count"][species] = stats["species_count"].get(species, 0) + 1

        if (i + 1) % 50 == 0:
            logger.info(f"  进度: {i + 1}/{len(photo_tasks)} 条, 已下载 {total_downloaded} 张")
            save_json(hash_path, seen_hashes)

    stats["photos_downloaded"] = total_downloaded
    save_json(os.path.join(output_dir, STATS_FILE), stats)
    save_json(hash_path, seen_hashes)

    logger.info(f"\n{'=' * 60}")
    logger.info(f"Download API 模式完成！下载 {total_downloaded} 张图片")
    logger.info(f"{'=' * 60}")


def check_download_status(client: GBIFClient, download_key: str, logger: logging.Logger):
    """Report the status of an existing GBIF download request."""
    data = client.get(f"/occurrence/download/{download_key}")
    if data:
        logger.info(f"Download Key:     {download_key}")
        logger.info(f"Status:           {data.get('status')}")
        logger.info(f"Total Records:    {data.get('totalRecords', 0):,}")
        logger.info(f"Download Link:    {data.get('downloadLink', 'N/A')}")
        logger.info(f"Created:          {data.get('created', '?')}")
        logger.info(f"Modified:         {data.get('modified', '?')}")
    else:
        logger.error(f"无法查询 Download Key: {download_key}")


# ============================================================================

# ============================================================================

def run(args: argparse.Namespace) -> None:
    """Dispatch the requested collection mode."""
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(args.output_dir)

    logger.info("=" * 60)
    logger.info("GBIF 草莓图片爬虫启动")
    logger.info(f"输出目录: {args.output_dir}")
    logger.info(f"模式: {'Download API' if args.download else 'Search API'}")
    logger.info("=" * 60)

    if Image is None:
        logger.warning("Pillow 未安装，跳过图片验证")
    if imagehash is None:
        logger.warning("imagehash 未安装，跳过内容去重")

    
    logger.info(
        "提示: GBIF 中大量数据来自 iNaturalist。"
        "如已用 crawl_inaturalist.py 爬过，可加 --exclude_inat 避免重复。"
    )

    client = GBIFClient(logger, os.environ.get('GBIF_USERNAME'), os.environ.get('GBIF_PASSWORD'))

    
    if args.check_download:
        check_download_status(client, args.check_download, logger)
        return

    
    taxon_key = args.taxon_key
    taxon_name = getattr(args, 'taxon_name', DEFAULT_TAXON_NAME) or DEFAULT_TAXON_NAME
    if taxon_key is None:
        taxon_key = resolve_taxon_key(client, taxon_name)
        if taxon_key is None:
            logger.error(f"无法确定 {taxon_name} 的 taxonKey")
            return
    else:
        logger.info(f"使用指定 taxonKey: {taxon_key}")

    
    if args.download:
        crawl_download_mode(
            client, taxon_key, args.output_dir, args.max_num,
            args.country, args.exclude_inat, logger,
        )
    else:
        crawl_search_mode(
            client, taxon_key, args.output_dir, args.max_num,
            args.country, args.exclude_inat, logger,
        )


# ============================================================================

# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GBIF 草莓图片爬虫 — Search API 或 Download API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m saf.collection.sources.gbif --max_num 5000
  python -m saf.collection.sources.gbif --taxon_key 3029779 --country CN
  python -m saf.collection.sources.gbif --exclude_inat --max_num 5000
  python -m saf.collection.sources.gbif --download
  python -m saf.collection.sources.gbif --check_download 0001234-240000
        """,
    )
    parser.add_argument("--taxon_key", type=int, default=None,
                        help="指定 GBIF taxonKey（默认自动查询 Fragaria）")
    parser.add_argument("--taxon_name", type=str, default=DEFAULT_TAXON_NAME,
                        help=f"物种名称（默认: {DEFAULT_TAXON_NAME}）")
    parser.add_argument("--max_num", type=int, default=DEFAULT_MAX_NUM,
                        help=f"最大下载图片数 (默认: {DEFAULT_MAX_NUM})")
    parser.add_argument("--output_dir", type=str,
                        default="data/collected/gbif",
                        help="输出根目录")
    parser.add_argument("--country", type=str, default=None,
                        help="按国家过滤（ISO 两字母代码，如 CN, JP, US）")
    parser.add_argument("--exclude_inat", action="store_true",
                        help="排除 iNaturalist 来源（避免与 crawl_inaturalist.py 重复）")

    
    parser.add_argument("--download", action="store_true",
                        help="使用 Download API 模式（需要 GBIF 账号）")
    parser.add_argument("--check_download", type=str, default=None,
                        help="查询 Download 请求状态")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
