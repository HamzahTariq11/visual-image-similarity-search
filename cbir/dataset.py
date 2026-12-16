from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

from .images import InvalidImage, read_image
from .settings import ROOT


DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
DTD_MD5 = "fff73e5086ae6bdbea199a49dfb8a4c1"
DATA = ROOT / "data"
MANIFEST = DATA / "dtd.csv"


def archive_valid(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest() == DTD_MD5


def acquire(root: Path = DATA) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "dtd-r1.0.1.tar.gz"
    if not archive_valid(archive):
        partial = archive.with_suffix(".download")
        last_error = None
        for url in (DTD_URL, "https://thor.robots.ox.ac.uk/dtd/dtd-r1.0.1.tar.gz"):
            try:
                print(f"Downloading {url}", flush=True)
                with urlopen(url, timeout=90) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
                if not archive_valid(partial):
                    raise ValueError("The archive failed its published MD5 checksum.")
                partial.replace(archive)
                break
            except (OSError, ValueError) as error:
                last_error = error
        else:
            raise RuntimeError("Could not acquire the official DTD release.") from last_error
    extracted = raw / "dtd"
    if not (extracted / ".complete").exists():
        count = 0
        with tarfile.open(archive, "r|gz") as package:
            for item in package:
                parts = PurePosixPath(item.name).parts
                if (not item.isfile() or len(parts) < 3 or parts[0] != "dtd"
                        or parts[1] not in {"images", "labels"}
                        or any(part in {"..", "."} or ":" in part or "\\" in part for part in parts)):
                    continue
                if parts[1] == "images" and PurePosixPath(item.name).suffix.lower() not in {".jpg", ".jpeg"}:
                    continue
                path = raw.joinpath(*parts)
                if not path.resolve().is_relative_to(raw.resolve()):
                    raise ValueError("Archive path escaped the data directory.")
                path.parent.mkdir(parents=True, exist_ok=True)
                with package.extractfile(item) as source, path.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                count += parts[1] == "images"
        if count != 5640:
            raise ValueError(f"Expected 5640 source images, extracted {count}.")
        (extracted / ".complete").touch()
    return extracted


def duplicate_signature(image: Image.Image):
    gray = image.convert("L")
    low = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    frequencies = cv2.dct(low)[:8, :8]
    dhash = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    hashes = []
    for bits in (frequencies >= np.median(frequencies.ravel()[1:]), dhash[:, 1:] > dhash[:, :-1]):
        hashes.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
    thumb = np.asarray(image.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
    return hashes, thumb


def prepare(extracted: Path, output: Path = MANIFEST) -> dict:
    partitions = {}
    for split in ("train", "val", "test"):
        lines = (extracted / "labels" / f"{split}1.txt").read_text().splitlines()
        for name in lines:
            if name in partitions:
                raise ValueError(f"Overlapping DTD split entry {name}")
            partitions[name] = split
    if len(partitions) != 5640:
        raise ValueError("Incomplete DTD partition 1.")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, rejected = [], []
    exact = {}
    hashes = np.empty((len(partitions), 2), dtype=np.uint64)
    thumbnails = []
    for index, (name, split) in enumerate(partitions.items(), 1):
        relative = Path("raw", "dtd", "images", *PurePosixPath(name).parts)
        path = extracted / "images" / name
        try:
            decoded = read_image(path)
        except InvalidImage:
            rejected.append({"image": name, "reason": "invalid"})
            continue
        first = exact.get(decoded.digest)
        if first is not None:
            rejected.append({"image": name, "reason": "exact", "kept": first})
            continue
        signature, thumbnail = duplicate_signature(decoded.image)
        distance = np.bitwise_count(hashes[:len(rows)] ^ np.asarray(signature, dtype=np.uint64))
        candidates = np.flatnonzero((distance <= 6).all(axis=1))
        near = next((i for i in candidates if np.mean(np.abs(thumbnail - thumbnails[i])) <= 10), None)
        if near is not None:
            kept = rows[near]["name"]
            exact[decoded.digest] = kept
            rejected.append({"image": name, "reason": "near", "kept": kept})
            continue
        hashes[len(rows)] = signature
        thumbnails.append(thumbnail)
        exact[decoded.digest] = name
        rows.append({"path": relative.as_posix(), "name": name, "category": path.parent.name,
                     "split": split, "digest": decoded.digest})
        if index % 1000 == 0:
            print(f"Validated {index}/{len(partitions)} images", flush=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "name", "category", "split", "digest"))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    summary = {
        "source": DTD_URL, "partition": 1, "raw_images": len(partitions), "usable_images": len(rows),
        "by_category": dict(sorted(Counter(row["category"] for row in rows).items())),
        "by_split": dict(Counter(row["split"] for row in rows)),
        "rejected": dict(Counter(row["reason"] for row in rejected)), "rejected_images": rejected,
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
