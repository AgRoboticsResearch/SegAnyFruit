#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect multilingual fruit image queries using multiple search engines."""

import os
import sys
import json
import time
import shutil
import hashlib
import logging
import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import imagehash
except ImportError:
    imagehash = None

try:
    from icrawler.builtin import BingImageCrawler
    from icrawler.builtin.google import GoogleFeeder, GoogleParser
    from icrawler import Crawler, ImageDownloader, Parser
    HAS_ICRAWLER = True
except ImportError:
    HAS_ICRAWLER = False

try:
    from ddgs import DDGS
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False

import requests as _requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================================

# ============================================================================

KEYWORDS_CONFIG: Dict[str, List[str]] = {
    
    "multilingual": [
        "strawberry",
        "strawberries",
        "草莓",
        "いちご",
        "イチゴ",
        "딸기",
        "fraise",
        "Erdbeere",
        "fresa",
        "fragola",
        "morango",
        "клубника",
        "فراولة",
        "สตรอว์เบอร์รี",
    ],

    
    "cultivation": [
        "strawberry greenhouse hydroponics",
        "strawberry raised beds",
        "strawberry field plastic mulch",
        "strawberry vertical farming",
        "strawberry hanging basket",
    ],

    
    "condition": [
        "unripe green strawberry",
        "overripe strawberry",
        "strawberry gray mold botrytis",
        "strawberry powdery mildew",
        "strawberry anthracnose",
        "frozen strawberry",
    ],

    
    "extreme": [
        "harvesting strawberry at night",
        "strawberry sorting line crate",
        "strawberry under rain",
        "strawberry in fog",
        "strawberry backlight photography",
    ],

    
    "hard_negative": [
        "red mesh bag fruit",
        "cherry tomato greenhouse",
        "red plastic crate harvesting",
        "raspberry close up",
        "red bell pepper",
        "cranberry harvest",
        "red ornament ball",
        "strawberry pattern fabric",
        "strawberry toy fake",
    ],
}


DEFAULT_MAX_NUM = 10000


MAX_RETRIES = 3


PROGRESS_FILE = "crawl_progress.json"
HASH_FILE = "seen_hashes.json"
LOG_FILE = "crawl_log.txt"


# ============================================================================

# ============================================================================

def setup_logger(output_dir: str) -> logging.Logger:
    """Configure console and file logging."""
    logger = logging.getLogger("StrawberryCrawler")
    logger.setLevel(logging.DEBUG)

    
    if logger.handlers:
        return logger

    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-7s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    
    log_path = os.path.join(output_dir, LOG_FILE)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-7s [%(funcName)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    return logger


def keyword_to_dirname(keyword: str) -> str:
    """Convert a search query to a safe directory name."""
    
    name = keyword.strip().replace(" ", "_")
    
    name = re.sub(r'[<>:"/\\|?*]', '', name)
    
    if not name:
        name = hashlib.md5(keyword.encode("utf-8")).hexdigest()[:12]
    return name


def load_json(filepath: str) -> dict:
    """Load saved JSON, returning an empty mapping when unavailable."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_json(filepath: str, data: dict) -> None:
    """Write JSON atomically."""
    tmp_path = filepath + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    shutil.move(tmp_path, filepath)


def compute_phash(image_path: str) -> Optional[str]:
    """Compute the perceptual image hash."""
    if Image is None or imagehash is None:
        return None
    try:
        img = Image.open(image_path)
        img.verify()  
        img = Image.open(image_path)  
        h = imagehash.phash(img)
        return str(h)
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
        logger.warning(f"无效图片已删除: {image_path} ({e})")
        try:
            os.remove(image_path)
        except OSError:
            pass
        return False


def deduplicate_images(
    image_dir: str,
    seen_hashes: dict,
    logger: logging.Logger,
) -> Tuple[int, int]:
    """Remove perceptual-hash duplicates from the image directory."""
    if imagehash is None or Image is None:
        logger.warning("imagehash 或 PIL 未安装，跳过去重步骤")
        return 0, 0

    kept = 0
    removed = 0

    if not os.path.isdir(image_dir):
        return kept, removed

    for fname in sorted(os.listdir(image_dir)):
        fpath = os.path.join(image_dir, fname)
        if not os.path.isfile(fpath):
            continue

        h = compute_phash(fpath)
        if h is None:
            
            logger.warning(f"无法计算哈希（无效图片），删除: {fpath}")
            try:
                os.remove(fpath)
            except OSError:
                pass
            removed += 1
            continue

        if h in seen_hashes:
            
            if os.path.realpath(seen_hashes[h]) == os.path.realpath(fpath):
                kept += 1
                continue
            
            logger.debug(f"重复图片删除: {fpath} (与 {seen_hashes[h]} 相同)")
            try:
                os.remove(fpath)
            except OSError:
                pass
            removed += 1
        else:
            seen_hashes[h] = fpath
            kept += 1

    return kept, removed


# ============================================================================

# ============================================================================

if HAS_ICRAWLER:
    class FixedGoogleParser(GoogleParser):
        """Parse Google image results while handling malformed responses."""

        def parse(self, response):
            from bs4 import BeautifulSoup
            try:
                soup = BeautifulSoup(
                    response.content.decode("utf-8", "ignore"), "lxml"
                )
            except Exception:
                return  

            
            image_divs = soup.find_all(name="script")
            found_any = False
            for div in image_divs:
                txt = str(div)
                
                uris = re.findall(
                    r'"(https?://[^"]+\.(?:jpg|jpeg|png|bmp|webp))"', txt, re.IGNORECASE
                )
                if not uris:
                    uris = re.findall(
                        r"http[^\[\]\"'\s]*?\.(?:jpg|jpeg|png|bmp|webp)", txt, re.IGNORECASE
                    )
                
                uris = [
                    bytes(u, "utf-8").decode("unicode-escape", errors="ignore")
                    for u in uris
                    if "gstatic.com" not in u
                    and "google.com" not in u
                    and "googleapis.com" not in u
                    and len(u) > 20
                ]
                for uri in uris:
                    found_any = True
                    yield {"file_url": uri}

            
            if not found_any:
                for img in soup.find_all("img", src=True):
                    src = img["src"]
                    if src.startswith("http") and "gstatic" not in src:
                        yield {"file_url": src}

    class FixedGoogleImageCrawler(Crawler):
        """Google image crawler using the corrected response parser."""

        def __init__(
            self,
            feeder_cls=GoogleFeeder,
            parser_cls=FixedGoogleParser,
            downloader_cls=ImageDownloader,
            *args,
            **kwargs,
        ):
            super().__init__(feeder_cls, parser_cls, downloader_cls, *args, **kwargs)

        def crawl(
            self,
            keyword,
            filters=None,
            offset=0,
            max_num=1000,
            min_size=None,
            max_size=None,
            language=None,
            file_idx_offset=0,
            overwrite=False,
            max_idle_time=None,
        ):
            if offset + max_num > 1000:
                if offset > 1000:
                    self.logger.error("Offset cannot exceed 1000.")
                    return
                elif max_num > 1000:
                    max_num = 1000 - offset
            feeder_kwargs = dict(
                keyword=keyword, offset=offset, max_num=max_num,
                language=language, filters=filters,
            )
            downloader_kwargs = dict(
                max_num=max_num, min_size=min_size, max_size=max_size,
                file_idx_offset=file_idx_offset, overwrite=overwrite,
                max_idle_time=max_idle_time,
            )
            super().crawl(
                feeder_kwargs=feeder_kwargs, downloader_kwargs=downloader_kwargs
            )


# ============================================================================

# ============================================================================

def _download_single_image(
    url: str, save_dir: str, idx: int, timeout: int = 15
) -> Optional[str]:
    """Return the saved image path, or None on failure."""
    try:
        resp = _requests.get(url, timeout=timeout, stream=True, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36",
        })
        if resp.status_code != 200:
            return None
        
        ct = resp.headers.get("Content-Type", "")
        if "png" in ct:
            ext = ".png"
        elif "webp" in ct:
            ext = ".webp"
        elif "gif" in ct:
            ext = ".gif"
        elif "bmp" in ct:
            ext = ".bmp"
        else:
            ext = ".jpg"
        fpath = os.path.join(save_dir, f"{idx:06d}{ext}")
        with open(fpath, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        
        if os.path.getsize(fpath) < 1024:  # < 1KB
            os.remove(fpath)
            return None
        return fpath
    except Exception:
        return None


def crawl_with_ddgs(
    keyword: str,
    save_dir: str,
    max_num: int,
    logger: logging.Logger,
) -> int:
    """Search with DuckDuckGo and download the returned images concurrently."""
    if not HAS_DDGS:
        logger.debug("ddgs is unavailable; skipping DuckDuckGo.")
        return 0

    os.makedirs(save_dir, exist_ok=True)
    existing = set(os.listdir(save_dir))
    start_idx = len(existing)

    try:
        ddgs = DDGS(timeout=20)
        results = list(ddgs.images(keyword, max_results=max_num))
    except Exception as e:
        logger.warning(f"  DuckDuckGo 搜索失败: {e}")
        return 0

    if not results:
        return 0

    urls = [r["image"] for r in results if r.get("image")]
    logger.info(f"  DuckDuckGo 获取到 {len(urls)} 个图片 URL，开始下载...")

    downloaded = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(
                _download_single_image, url, save_dir, start_idx + i
            ): url
            for i, url in enumerate(urls)
        }
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                downloaded += 1

    return downloaded


# ============================================================================

# ============================================================================

def _count_files(directory: str) -> int:
    """Count files in a directory."""
    if not os.path.isdir(directory):
        return 0
    return len([f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))])


def crawl_with_engines(
    keyword: str,
    save_dir: str,
    max_num: int,
    logger: logging.Logger,
) -> int:
    """Try the configured image-search engines in order."""
    os.makedirs(save_dir, exist_ok=True)
    before_count = _count_files(save_dir)
    total_downloaded = 0

    
    if HAS_ICRAWLER:
        try:
            remaining = max_num - total_downloaded
            logger.info(f"  [Bing] 爬取 \"{keyword}\" (目标 {remaining} 张)...")
            crawler = BingImageCrawler(
                storage={"root_dir": save_dir},
                downloader_threads=4,
                log_level=logging.WARNING,
            )
            crawler.crawl(
                keyword=keyword,
                max_num=remaining,
                file_idx_offset="auto",
            )
            current = _count_files(save_dir)
            got = current - before_count - total_downloaded
            if got > 0:
                total_downloaded += got
                logger.info(f"  [Bing] 成功下载 {got} 张图片 (累计 {total_downloaded})")
            else:
                logger.warning(f"  [Bing] 未下载到图片")
        except Exception as e:
            logger.warning(f"  [Bing] 引擎异常: {e}")

    
    if total_downloaded >= max_num:
        return total_downloaded

    
    if HAS_ICRAWLER:
        try:
            remaining = max_num - total_downloaded
            logger.info(f"  [Google] 补充爬取 \"{keyword}\" (目标 {remaining} 张)...")
            crawler = FixedGoogleImageCrawler(
                storage={"root_dir": save_dir},
                downloader_threads=4,
                log_level=logging.WARNING,
            )
            crawler.crawl(
                keyword=keyword,
                max_num=remaining,
                file_idx_offset="auto",
            )
            current = _count_files(save_dir)
            got = current - before_count - total_downloaded
            if got > 0:
                total_downloaded += got
                logger.info(f"  [Google] 成功下载 {got} 张图片 (累计 {total_downloaded})")
            else:
                logger.debug(f"  [Google] 未下载到图片（Google 反爬限制，属正常情况）")
        except Exception as e:
            logger.debug(f"  [Google] 引擎异常: {e}")

    if total_downloaded >= max_num:
        return total_downloaded

    
    if HAS_DDGS:
        try:
            remaining = max_num - total_downloaded
            logger.info(f"  [DuckDuckGo] 补充爬取 \"{keyword}\" (目标 {remaining} 张)...")
            got = crawl_with_ddgs(keyword, save_dir, remaining, logger)
            if got > 0:
                total_downloaded += got
                logger.info(f"  [DuckDuckGo] 成功下载 {got} 张图片 (累计 {total_downloaded})")
            else:
                logger.debug(f"  [DuckDuckGo] 未下载到图片")
        except Exception as e:
            logger.debug(f"  [DuckDuckGo] 引擎异常: {e}")

    if total_downloaded == 0:
        logger.warning(f"  所有引擎均未能下载到图片")

    return total_downloaded


def crawl_single_keyword(
    keyword: str,
    category: str,
    output_dir: str,
    max_num: int,
    seen_hashes: dict,
    progress: dict,
    logger: logging.Logger,
) -> int:
    """Collect one query with retries, image validation, and deduplication."""
    
    dirname = keyword_to_dirname(keyword)
    save_dir = os.path.join(output_dir, category, dirname)
    os.makedirs(save_dir, exist_ok=True)

    
    progress_key = f"{category}/{dirname}"

    
    if progress.get(progress_key, {}).get("done", False):
        prev_count = progress.get(progress_key, {}).get("count", 0)
        if prev_count >= max_num:
            logger.info(f"[跳过] 已完成: {category}/{dirname} ({keyword}), 共 {prev_count} 张, 已满足目标 {max_num}")
            return prev_count
        else:
            logger.info(f"[继续] {category}/{dirname} ({keyword}) 已有 {prev_count} 张, 目标 {max_num} 张, 继续下载")

    logger.info(f"[开始] 类别={category}, 关键词=\"{keyword}\", 目录={dirname}")

    
    downloaded = 0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            downloaded = crawl_with_engines(keyword, save_dir, max_num, logger)
            if downloaded > 0:
                break
            logger.warning(f"  第 {attempt}/{MAX_RETRIES} 次尝试未获取到图片")
        except Exception as e:
            logger.error(f"  第 {attempt}/{MAX_RETRIES} 次尝试异常: {e}")
        if attempt < MAX_RETRIES:
            wait = attempt * 5  
            logger.info(f"  等待 {wait} 秒后重试...")
            time.sleep(wait)

    
    valid_count = 0
    if os.path.isdir(save_dir):
        for fname in os.listdir(save_dir):
            fpath = os.path.join(save_dir, fname)
            if os.path.isfile(fpath):
                if validate_image(fpath, logger):
                    valid_count += 1

    
    kept, removed = deduplicate_images(save_dir, seen_hashes, logger)
    if removed > 0:
        logger.info(f"  去重: 保留 {kept} 张, 删除 {removed} 张重复/无效图片")

    
    final_count = len([
        f for f in os.listdir(save_dir)
        if os.path.isfile(os.path.join(save_dir, f))
    ]) if os.path.isdir(save_dir) else 0

    
    progress[progress_key] = {
        "keyword": keyword,
        "category": category,
        "done": True,
        "count": final_count,
        "downloaded": downloaded,
        "removed_duplicates": removed,
    }

    logger.info(f"[完成] {category}/{dirname}: 最终保留 {final_count} 张图片")
    return final_count


# ============================================================================

# ============================================================================

def run_crawl(
    output_dir: str,
    max_num: int,
    category_filter: Optional[str] = None,
    keywords_config: Optional[Dict[str, List[str]]] = None,
) -> None:
    """Run the collection pipeline with the requested query configuration."""
    
    os.makedirs(output_dir, exist_ok=True)

    
    logger = setup_logger(output_dir)
    logger.info("=" * 60)
    logger.info("草莓图像爬虫启动")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"每关键词最大爬取数: {max_num}")
    logger.info(f"类别过滤: {category_filter or '全部'}")
    logger.info("=" * 60)

    
    if not HAS_ICRAWLER:
        logger.error("❌ icrawler 未安装！请执行: pip install icrawler")
        logger.error("   或参考 requirements_crawl.txt 安装所有依赖")
        sys.exit(1)
    if HAS_DDGS:
        logger.info("✅ DuckDuckGo 引擎可用（作为补充）")
    else:
        logger.info("ℹ️  duckduckgo_search 未安装，仅使用 Bing + Google 引擎")
    if Image is None:
        logger.warning("⚠️  Pillow 未安装，将跳过图片验证步骤")
    if imagehash is None:
        logger.warning("⚠️  imagehash 未安装，将跳过去重步骤")

    
    progress_path = os.path.join(output_dir, PROGRESS_FILE)
    hash_path = os.path.join(output_dir, HASH_FILE)
    progress = load_json(progress_path)
    seen_hashes = load_json(hash_path)

    logger.info(f"已加载进度记录: {len(progress)} 条")
    logger.info(f"已加载哈希记录: {len(seen_hashes)} 条")

    
    _kw_config = keywords_config if keywords_config is not None else KEYWORDS_CONFIG
    if category_filter:
        if category_filter not in _kw_config:
            logger.error(f"未知类别: {category_filter}")
            logger.error(f"可用类别: {', '.join(_kw_config.keys())}")
            sys.exit(1)
        categories = {category_filter: _kw_config[category_filter]}
    else:
        categories = _kw_config

    
    stats: Dict[str, Dict[str, int]] = {}
    total_images = 0
    total_keywords = sum(len(kws) for kws in categories.values())
    current_idx = 0

    
    for cat_name, keywords in categories.items():
        logger.info(f"\n{'─' * 50}")
        logger.info(f"📂 类别: {cat_name} ({len(keywords)} 个关键词)")
        logger.info(f"{'─' * 50}")

        cat_stats = {"downloaded": 0, "keywords_done": 0, "keywords_failed": 0}

        for keyword in keywords:
            current_idx += 1
            logger.info(f"\n[{current_idx}/{total_keywords}] 处理关键词: \"{keyword}\"")

            try:
                count = crawl_single_keyword(
                    keyword=keyword,
                    category=cat_name,
                    output_dir=output_dir,
                    max_num=max_num,
                    seen_hashes=seen_hashes,
                    progress=progress,
                    logger=logger,
                )
                cat_stats["downloaded"] += count
                cat_stats["keywords_done"] += 1
                total_images += count
            except Exception as e:
                logger.error(f"❌ 关键词 \"{keyword}\" 爬取失败: {e}", exc_info=True)
                cat_stats["keywords_failed"] += 1
            finally:
                
                save_json(progress_path, progress)
                save_json(hash_path, seen_hashes)

        stats[cat_name] = cat_stats

    
    logger.info(f"\n{'=' * 60}")
    logger.info("📊 爬取完成！最终统计：")
    logger.info(f"{'=' * 60}")
    for cat_name, s in stats.items():
        logger.info(
            f"  {cat_name:20s} | "
            f"完成: {s['keywords_done']:3d} | "
            f"失败: {s['keywords_failed']:3d} | "
            f"图片: {s['downloaded']:6d}"
        )
    logger.info(f"{'─' * 60}")
    logger.info(f"  {'合计':20s} | 图片总数: {total_images}")
    logger.info(f"  全局去重哈希库大小: {len(seen_hashes)}")
    logger.info(f"{'=' * 60}")


def parse_args() -> argparse.Namespace:
    """Parse command-line collection options."""
    parser = argparse.ArgumentParser(
        description="草莓图像爬虫 — 从 Google/Bing Images 批量爬取草莓相关图像",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m saf.collection.sources.search
  python -m saf.collection.sources.search --max_num 500
  python -m saf.collection.sources.search --category cultivation --max_num 100
  python -m saf.collection.sources.search --output_dir data/collected/search
        """,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/collected/search",
        help="图片输出根目录 (默认: 脚本同级目录下的 strawberry_dataset/)",
    )
    parser.add_argument(
        "--max_num",
        type=int,
        default=DEFAULT_MAX_NUM,
        help=f"每个关键词最大爬取图片数 (默认: {DEFAULT_MAX_NUM})",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        choices=list(KEYWORDS_CONFIG.keys()),
        help="只爬取指定类别 (默认: 全部类别)",
    )
    return parser.parse_args()


# ============================================================================

# ============================================================================

if __name__ == "__main__":
    args = parse_args()
    run_crawl(
        output_dir=args.output_dir,
        max_num=args.max_num,
        category_filter=args.category,
    )
