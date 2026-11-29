"""Fetch the Bengali romanization lexicons from Google's Dakshina dataset (CC BY-SA 4.0).

Roark et al. 2020, "Processing South Asian Languages Written in the Latin Script: the Dakshina
Dataset", github.com/google-research-datasets/dakshina. The official archive is a 2 GB
uncompressed tar; it is streamed and only ``bn/lexicons/*`` is kept, stopping as soon as those
files have been read, so most of the archive is never downloaded.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
PREFIX = "dakshina_dataset_v1.0/bn/lexicons/"
OUT_DIR = Path(__file__).with_name("data") / "dakshina_bn"
SPLITS = ("train", "dev", "test")


def path_for(split: str) -> Path:
    return OUT_DIR / f"bn.translit.sampled.{split}.tsv"


def fetch() -> None:
    if all(path_for(s).exists() for s in SPLITS):
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    found = 0
    with urllib.request.urlopen(URL) as response, tarfile.open(fileobj=response, mode="r|") as tar:
        for member in tar:
            if member.isfile() and member.name.startswith(PREFIX):
                data = tar.extractfile(member)
                assert data is not None
                (OUT_DIR / Path(member.name).name).write_bytes(data.read())
                found += 1
                print(f"saved {member.name}")
            elif found:
                break  # lexicon files are contiguous in the archive


def load(split: str) -> list[tuple[str, str, int]]:
    """(native Bangla word, romanization, attestation count) rows for a split."""
    fetch()
    rows = []
    for line in path_for(split).read_text(encoding="utf-8").splitlines():
        native, roman, count = line.split("\t")
        rows.append((native, roman, int(count)))
    return rows


if __name__ == "__main__":
    fetch()
    for split in SPLITS:
        print(split, len(load(split)), "rows")
