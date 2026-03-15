import logging
from pathlib import Path

import webdataset as wds

from services.filters.language import is_valid_language
from services.readers.common_crawl import read_wet
from settings.base import BASE_DIR
from settings.config import get_config
from settings.logger import init_logger

logger = logging.getLogger(__name__)

WET_DIR = BASE_DIR / "datasets" / "commoncrawl"
OUTPUT_DIR = BASE_DIR / "datasets" / "webdataset"
SHARD_PATTERN = "cc-%06d.tar"
SHARD_MAXCOUNT = 10_000
ALLOWED_LANGS = ["en", "ru"]
MIN_TEXT_CHARS = 200


def iter_wet_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*.wet.gz"))
    if not files:
        logger.warning("No .wet.gz files found in %s", root)
    return files


def normalize_text(text: str) -> str:
    cleaned = " ".join(text.split())
    return cleaned.strip()


def main():
    wet_files = iter_wet_files(WET_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shard_path = OUTPUT_DIR / SHARD_PATTERN

    total = 0
    kept = 0
    with wds.ShardWriter(str(shard_path), maxcount=SHARD_MAXCOUNT) as sink:
        for wet_path in wet_files:
            logger.info("Processing %s", wet_path)
            for text in read_wet(wet_path):
                total += 1
                if not is_valid_language(text, ALLOWED_LANGS):
                    continue
                # text = normalize_text(text)
                if len(text) < MIN_TEXT_CHARS:
                    continue
                key = f"{kept:012d}"
                sink.write({"__key__": key, "txt": text})
                kept += 1

    logger.info("Done. total=%s kept=%s", total, kept)


if __name__ == "__main__":
    init_logger(config=get_config())
    main()
