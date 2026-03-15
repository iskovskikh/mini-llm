from pathlib import Path
from typing import Generator

from warcio.archiveiterator import ArchiveIterator
import gzip


def read_wet(path: Path) -> Generator[str, None, None]:
    with gzip.open(path, "rb") as stream:
        for record in ArchiveIterator(stream):
            if record.rec_type == "conversion":
                text = record.content_stream().read().decode("utf-8")
                yield text
