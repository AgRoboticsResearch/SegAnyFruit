#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect iNaturalist observation photographs with resumable request quotas."""

import os
import sys
import json
import time
import shutil
import logging
import argparse
import hashlib
import re
from datetime import date, datetime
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


API_BASE = "https://api.inaturalist.org/v2"


DEFAULT_TAXON_NAME = "Fragaria"


PER_PAGE = 200          
DEFAULT_MAX_NUM = 5000  
DEFAULT_DAILY_LIMIT = 9000  


MIN_REQUEST_INTERVAL = 1.05  
RATE_429_PAUSE = 65          


DOWNLOAD_TIMEOUT = 30     
DOWNLOAD_THREADS = 4      
MAX_RETRIES = 3           


PROGRESS_FILE = "inat_progress.json"
HASH_FILE = "seen_hashes.json"
DAILY_COUNT_FILE = "daily_request_count.json"
METADATA_FILE = "metadata.jsonl"
STATS_FILE = "download_stats.json"
LOG_FILE = "crawl_inat_log.txt"


SIZE_PRIORITY = ["original", "large", "medium"]

# User-Agent
USER_AGENT = "SAF-iNaturalistCrawler/1.0 (fruit image research)"


# ============================================================================

# ============================================================================

def setup_logger(output_dir: str) -> logging.Logger:
    """Configure console and file logging."""
    logger = logging.getLogger("iNatCrawler")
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


def upgrade_photo_url(url: str, target_size: str = "original") -> str:
    """Replace the iNaturalist photograph size in its URL."""
    for size in ["square", "small", "medium", "large", "original", "thumb"]:
        if size in url:
            return url.replace(size, target_size)
    return url


# ============================================================================

# ============================================================================

class RateLimiter:
    """Track the iNaturalist request interval and daily quota."""

    def __init__(self, daily_limit: int, count_file: str, logger: logging.Logger):
        self.daily_limit = daily_limit
        self.count_file = count_file
        self.logger = logger
        self._last_request_time = 0.0
        self._today = date.today().isoformat()

        
        saved = load_json(count_file)
        if saved.get("date") == self._today:
            self._daily_count = saved.get("count", 0)
            logger.info(f"今日已使用 {self._daily_count} 次 API 请求")
        else:
            self._daily_count = 0

    @property
    def daily_count(self) -> int:
        return self._daily_count

    @property
    def daily_remaining(self) -> int:
        return max(0, self.daily_limit - self._daily_count)

    def check_daily_limit(self) -> bool:
        """Return whether another request is allowed by the daily quota."""
        if self._daily_count >= self.daily_limit:
            self.logger.warning(
                f"已达每日请求上限 ({self.daily_limit})！"
                f"请明天再继续运行，脚本支持断点续爬。"
            )
            return False
        if self.daily_limit - self._daily_count <= 100:
            self.logger.warning(
                f"今日请求余量不足 ({self.daily_remaining} 次)，即将耗尽"
            )
        return True

    def wait_and_count(self) -> bool:
        """Wait for the request interval, then increment the counter."""
        if not self.check_daily_limit():
            return False

        
        elapsed = time.time() - self._last_request_time
        if elapsed < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - elapsed)

        self._last_request_time = time.time()
        self._daily_count += 1

        
        if self._daily_count % 10 == 0:
            self._persist()

        return True

    def handle_429(self) -> None:
        """Pause after an HTTP 429 response."""
        self.logger.warning(
            f"收到 429 速率限制！暂停 {RATE_429_PAUSE} 秒..."
        )
        time.sleep(RATE_429_PAUSE)

    def _persist(self) -> None:
        """Persist the daily request counter."""
        save_json(self.count_file, {
            "date": self._today,
            "count": self._daily_count,
        })

    def finalize(self) -> None:
        """Save the final request count."""
        self._persist()


# ============================================================================

# ============================================================================

def api_get(
    session: _requests.Session,
    endpoint: str,
    params: dict,
    rate_limiter: RateLimiter,
    logger: logging.Logger,
) -> Optional[dict]:
    """Issue an iNaturalist GET request with rate limiting and retries."""
    url = f"{API_BASE}{endpoint}"

    for attempt in range(1, MAX_RETRIES + 1):
        
        if not rate_limiter.wait_and_count():
            return None  

        try:
            resp = session.get(url, params=params, timeout=20)

            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                rate_limiter.handle_429()
                continue
            elif resp.status_code == 422:
                logger.warning(f"API 参数错误 (422): {resp.text[:200]}")
                return None
            else:
                logger.warning(
                    f"API 请求失败 (HTTP {resp.status_code}), "
                    f"第 {attempt}/{MAX_RETRIES} 次"
                )

        except _requests.RequestException as e:
            logger.warning(f"API 请求异常 (第 {attempt}/{MAX_RETRIES} 次): {e}")

        if attempt < MAX_RETRIES:
            wait = attempt * 3
            time.sleep(wait)

    return None


# ============================================================================

# ============================================================================

def resolve_taxon_id(
    session: _requests.Session,
    taxon_name: str,
    rate_limiter: RateLimiter,
    logger: logging.Logger,
) -> Optional[int]:
    """Resolve a scientific name to an iNaturalist taxon ID."""
    logger.info(f"查询分类: \"{taxon_name}\"...")
    data = api_get(session, "/taxa", {
        "q": taxon_name,
        "fields": "(name:!t,rank:!t,observations_count:!t,id:!t)",
    }, rate_limiter, logger)

    if not data or not data.get("results"):
        logger.error(f"未找到分类: {taxon_name}")
        return None

    
    for t in data["results"]:
        if t.get("name", "").lower() == taxon_name.lower():
            logger.info(
                f"找到分类: {t['name']} (id={t['id']}, "
                f"rank={t.get('rank','?')}, "
                f"observations={t.get('observations_count',0):,})"
            )
            return t["id"]

    
    t = data["results"][0]
    logger.info(
        f"使用最佳匹配: {t['name']} (id={t['id']}, "
        f"rank={t.get('rank','?')}, "
        f"observations={t.get('observations_count',0):,})"
    )
    return t["id"]


def fetch_observations_page(
    session: _requests.Session,
    taxon_id: int,
    page: int,
    rate_limiter: RateLimiter,
    logger: logging.Logger,
    place_id: Optional[int] = None,
    d1: Optional[str] = None,
    d2: Optional[str] = None,
) -> Tuple[List[dict], int]:
    """Fetch one page of observations."""
    params = {
        "taxon_id": taxon_id,
        "photos": "true",
        "quality_grade": "research",
        "per_page": PER_PAGE,
        "page": page,
        "order": "desc",
        "order_by": "created_at",
        "fields": "(photos:(url:!t,license_code:!t,id:!t),"
                  "location:!t,taxon:(name:!t,id:!t),"
                  "place_guess:!t,uuid:!t,observed_on:!t,"
                  "quality_grade:!t)",
    }
    if place_id:
        params["place_id"] = place_id
    if d1:
        params["d1"] = d1
    if d2:
        params["d2"] = d2

    data = api_get(session, "/observations", params, rate_limiter, logger)
    if data is None:
        return [], 0

    total = data.get("total_results", 0)
    results = data.get("results", [])
    return results, total


def download_photo(
    session: _requests.Session,
    photo_url: str,
    save_path: str,
) -> bool:
    """Download one photograph and report whether it succeeded."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(photo_url, timeout=DOWNLOAD_TIMEOUT, stream=True)
            if resp.status_code == 200:
                with open(save_path, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)
                if os.path.getsize(save_path) > 1024:
                    return True
                else:
                    os.remove(save_path)
                    return False
            elif resp.status_code in (403, 404, 410):
                return False
        except _requests.RequestException:
            pass
        if attempt < MAX_RETRIES - 1:
            time.sleep(1)
    return False


def download_photo_with_fallback(photo_url: str, save_path: str) -> Optional[str]:
    """Download with an independent session and return the successful URL."""
    with _requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        for size in SIZE_PRIORITY:
            url = upgrade_photo_url(photo_url, size)
            if download_photo(session, url, save_path):
                return url
    try:
        os.remove(save_path)  
    except FileNotFoundError:
        pass
    return None


# ============================================================================

# ============================================================================

def run_crawl(
    taxon_id: Optional[int],
    output_dir: str,
    max_num: int,
    daily_limit: int,
    open_license_only: bool,
    place_id: Optional[int],
    d1: Optional[str],
    d2: Optional[str],
    taxon_name: str = None,
) -> None:
    """Run the collection pipeline with the requested query configuration."""
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    logger = setup_logger(output_dir)
    logger.info("=" * 60)
    logger.info("iNaturalist 草莓图片爬虫启动")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"最大图片数: {max_num}")
    logger.info(f"每日请求上限: {daily_limit}")
    logger.info(f"仅开放许可: {open_license_only}")
    if place_id:
        logger.info(f"地区过滤: place_id={place_id}")
    if d1 or d2:
        logger.info(f"时间范围: {d1 or '...'} ~ {d2 or '...'}")
    logger.info("=" * 60)

    
    if Image is None:
        logger.warning("Pillow 未安装，跳过图片验证")
    if imagehash is None:
        logger.warning("imagehash 未安装，跳过内容去重")

    
    session = _requests.Session()
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    })

    
    count_file = os.path.join(output_dir, DAILY_COUNT_FILE)
    rate_limiter = RateLimiter(daily_limit, count_file, logger)

    if not rate_limiter.check_daily_limit():
        logger.info("今日请求已用完，请明天再运行。脚本支持断点续爬。")
        return

    
    _taxon_name = taxon_name or DEFAULT_TAXON_NAME
    if taxon_id is None:
        taxon_id = resolve_taxon_id(session, _taxon_name, rate_limiter, logger)
        if taxon_id is None:
            logger.error(f"无法确定 {_taxon_name} 的 taxon_id，退出")
            return
    else:
        logger.info(f"使用指定 taxon_id: {taxon_id}")

    
    progress_path = os.path.join(output_dir, PROGRESS_FILE)
    hash_path = os.path.join(output_dir, HASH_FILE)
    metadata_path = os.path.join(output_dir, METADATA_FILE)

    progress = load_json(progress_path)
    seen_hashes = load_json(hash_path)

    
    downloaded_photo_ids: set = set(progress.get("downloaded_photo_ids", []))
    start_page = progress.get("last_page", 0) + 1
    total_downloaded = progress.get("total_downloaded", 0)

    
    if progress.get("taxon_id") and progress["taxon_id"] != taxon_id:
        logger.warning(f"taxon_id 变更 ({progress['taxon_id']} → {taxon_id})，重置进度")
        start_page = 1
        total_downloaded = 0
        downloaded_photo_ids = set()

    logger.info(f"断点续爬: 从第 {start_page} 页开始, 已下载 {total_downloaded} 张")

    
    if start_page == 1:
        first_obs, total_results = fetch_observations_page(
            session, taxon_id, 1, rate_limiter, logger, place_id, d1, d2
        )
    else:
        
        _, total_results = fetch_observations_page(
            session, taxon_id, 1, rate_limiter, logger, place_id, d1, d2
        )
        first_obs = None  

    if total_results == 0:
        logger.warning("未找到任何观察记录")
        return

    total_pages = (total_results + PER_PAGE - 1) // PER_PAGE
    logger.info(f"共 {total_results:,} 条观察记录, 约 {total_pages} 页")

    
    stats = {
        "taxon_id": taxon_id,
        "total_observations": total_results,
        "photos_downloaded": total_downloaded,
        "photos_skipped_license": 0,
        "photos_skipped_duplicate": 0,
        "photos_failed": 0,
        "species_count": {},
    }

    
    page = start_page
    target_photos = max_num  

    while total_downloaded < target_photos and page <= total_pages:
        
        if not rate_limiter.check_daily_limit():
            logger.info("今日请求用完，保存进度后退出。明天运行将自动续爬。")
            break

        
        if page == 1 and first_obs is not None:
            observations = first_obs  
        else:
            observations, _ = fetch_observations_page(
                session, taxon_id, page, rate_limiter, logger, place_id, d1, d2
            )

        if not observations:
            logger.warning(f"第 {page} 页无数据，停止")
            break

        
        logger.info(
            f"[页 {page}/{total_pages}] 已下载 {total_downloaded}/{target_photos} 张 "
            f"| 今日请求 {rate_limiter.daily_count}/{daily_limit}"
        )

        
        candidates = []
        pending_ids = set()
        meta_records = []
        for obs in observations:
            obs_uuid = obs.get("uuid", "")
            taxon_info = obs.get("taxon") or {}
            taxon_name = taxon_info.get("name", "Fragaria")
            species_dir = taxon_name_to_dirname(taxon_name)
            save_dir = os.path.join(images_dir, species_dir)
            os.makedirs(save_dir, exist_ok=True)

            photos = obs.get("photos", [])
            if not photos:
                continue

            
            meta_record = {
                "observation_uuid": obs_uuid,
                "taxon_id": taxon_info.get("id"),
                "taxon_name": taxon_name,
                "location": obs.get("location", ""),
                "place_guess": obs.get("place_guess", ""),
                "quality_grade": obs.get("quality_grade", "research"),
                "observed_on": obs.get("observed_on", ""),
                "photos": [],
            }

            for photo_idx, photo in enumerate(photos):
                if len(candidates) >= target_photos - total_downloaded:
                    break

                photo_id = photo.get("id")
                photo_url = photo.get("url", "")
                license_code = photo.get("license_code", "")

                if not photo_id or not photo_url:
                    continue

                
                pid_str = str(photo_id)
                if pid_str in downloaded_photo_ids or pid_str in pending_ids:
                    stats["photos_skipped_duplicate"] += 1
                    continue

                
                is_open = "inaturalist-open-data" in photo_url
                if open_license_only and not is_open:
                    stats["photos_skipped_license"] += 1
                    continue

                
                fname = f"obs_{obs_uuid[:12]}_photo_{photo_idx + 1}.jpg"
                fpath = os.path.join(save_dir, fname)

                pending_ids.add(pid_str)
                candidates.append((photo_url, fpath, pid_str, photo_id,
                                   license_code, is_open, species_dir, fname,
                                   taxon_name, meta_record))
            meta_records.append(meta_record)

        with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as executor:
            futures = {
                executor.submit(
                    download_photo_with_fallback, candidate[0], candidate[1]
                ): candidate
                for candidate in candidates
            }
            for future in as_completed(futures):
                (_, fpath, pid_str, photo_id, license_code, is_open,
                 species_dir, fname, taxon_name, meta_record) = futures[future]
                try:
                    final_url = future.result()
                except Exception as exc:
                    logger.debug("下载异常 %s: %s", fname, exc)
                    final_url = None
                if not final_url or not validate_image(fpath, logger):
                    stats["photos_failed"] += 1
                    continue

                h = compute_phash(fpath)
                if h and h in seen_hashes:
                    logger.debug("内容重复: %s", fname)
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass
                    stats["photos_skipped_duplicate"] += 1
                    continue
                if h:
                    seen_hashes[h] = fpath

                downloaded_photo_ids.add(pid_str)
                total_downloaded += 1
                meta_record["photos"].append({
                    "photo_id": photo_id, "url": final_url,
                    "license": license_code, "open_license": is_open,
                    "local_path": os.path.join("images", species_dir, fname),
                })
                stats["species_count"][taxon_name] = (
                    stats["species_count"].get(taxon_name, 0) + 1
                )

        for meta_record in meta_records:
            if meta_record["photos"]:
                append_jsonl(metadata_path, meta_record)

        
        progress = {
            "taxon_id": taxon_id,
            "last_page": page,
            "total_downloaded": total_downloaded,
            "downloaded_photo_ids": list(downloaded_photo_ids),
        }
        save_json(progress_path, progress)
        save_json(hash_path, seen_hashes)

        if total_downloaded % 100 == 0 or page % 5 == 0:
            logger.debug(f"  进度已保存 (page={page}, photos={total_downloaded})")

        page += 1

    
    rate_limiter.finalize()
    stats["photos_downloaded"] = total_downloaded
    save_json(os.path.join(output_dir, STATS_FILE), stats)

    logger.info(f"\n{'=' * 60}")
    logger.info("爬取完成！统计汇总：")
    logger.info(f"{'=' * 60}")
    logger.info(f"  taxon_id:          {taxon_id}")
    logger.info(f"  总观察记录数:      {total_results:,}")
    logger.info(f"  已下载图片:        {total_downloaded}")
    logger.info(f"  跳过(许可):        {stats['photos_skipped_license']}")
    logger.info(f"  跳过(重复):        {stats['photos_skipped_duplicate']}")
    logger.info(f"  下载失败:          {stats['photos_failed']}")
    logger.info(f"  今日 API 请求:     {rate_limiter.daily_count}")
    logger.info(f"  物种分布:")
    for sp, cnt in sorted(stats["species_count"].items(), key=lambda x: -x[1]):
        logger.info(f"    {sp:30s}  {cnt:6d} 张")
    logger.info(f"{'=' * 60}")


# ============================================================================

# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="iNaturalist 草莓属观察照片爬虫 — 无需 API Key",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m saf.collection.sources.inaturalist --max_num 5000
  python -m saf.collection.sources.inaturalist --taxon_id 50299 --max_num 10000
  python -m saf.collection.sources.inaturalist --place_id 6903 --max_num 5000
  python -m saf.collection.sources.inaturalist --open_license_only --max_num 2000
        """,
    )
    parser.add_argument(
        "--taxon_id", type=int, default=None,
        help="指定 taxon_id（默认自动查询 Fragaria 属）",
    )
    parser.add_argument(
        "--taxon_name", type=str, default=None,
        help=f"物种名称（默认: {DEFAULT_TAXON_NAME}）",
    )
    parser.add_argument(
        "--max_num", type=int, default=DEFAULT_MAX_NUM,
        help=f"最大下载图片数 (默认: {DEFAULT_MAX_NUM})",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="data/collected/inaturalist",
        help="输出根目录",
    )
    parser.add_argument(
        "--daily_limit", type=int, default=DEFAULT_DAILY_LIMIT,
        help=f"每日 API 请求上限 (默认: {DEFAULT_DAILY_LIMIT})",
    )
    parser.add_argument(
        "--open_license_only", action="store_true",
        help="仅下载开放许可图片",
    )
    parser.add_argument(
        "--place_id", type=int, default=None,
        help="按地区过滤（iNaturalist place_id，如中国=6903）",
    )
    parser.add_argument(
        "--d1", type=str, default=None,
        help="观察日期起始（YYYY-MM-DD）",
    )
    parser.add_argument(
        "--d2", type=str, default=None,
        help="观察日期结束（YYYY-MM-DD）",
    )
    return parser.parse_args()


# ============================================================================

# ============================================================================

if __name__ == "__main__":
    args = parse_args()
    run_crawl(
        taxon_id=args.taxon_id,
        output_dir=args.output_dir,
        max_num=args.max_num,
        daily_limit=args.daily_limit,
        open_license_only=args.open_license_only,
        place_id=args.place_id,
        d1=args.d1,
        d2=args.d2,
        taxon_name=args.taxon_name,
    )
