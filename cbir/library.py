from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from time import perf_counter
from uuid import uuid4

from filelock import FileLock
import faiss
import numpy as np

from .features import DEFAULT_WEIGHTS, Extractor, Features, normalize, weights_for
from .images import DecodedImage, InvalidImage, read_image
from .settings import Settings


SCHEMA = """
CREATE TABLE IF NOT EXISTS state(
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    version TEXT NOT NULL, generation INTEGER NOT NULL, persisted INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS images(
    id INTEGER PRIMARY KEY,
    digest TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL, path TEXT NOT NULL, source TEXT NOT NULL,
    category TEXT NOT NULL, split TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'indexed' CHECK(status IN ('indexed', 'missing')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    deep BLOB NOT NULL, texture BLOB NOT NULL, colour BLOB NOT NULL, combined BLOB NOT NULL
);
"""


@dataclass(frozen=True)
class ImageRecord:
    id: int
    digest: str
    filename: str
    path: Path
    source: str
    category: str
    split: str
    width: int
    height: int
    status: str
    created_at: str


@dataclass(frozen=True)
class InputImage:
    path: Path
    source: str
    category: str
    split: str = ""
    digest: str | None = None


@dataclass(frozen=True)
class SearchHit:
    image: ImageRecord
    score: float
    groups: tuple[float, float, float]


@dataclass(frozen=True)
class Snapshot:
    generation: int
    ids: np.ndarray
    records: tuple[ImageRecord, ...]
    features: Features | None
    squared_norms: np.ndarray | None
    index: faiss.Index | None


def make_index(vectors: np.ndarray, ids: np.ndarray):
    faiss.omp_set_num_threads(1)
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
    index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids)
    return index


class Library:
    def __init__(self, settings: Settings, extractor: Extractor | None = None):
        self.settings = settings
        self.extractor = extractor or Extractor(settings)
        settings.storage.mkdir(parents=True, exist_ok=True)
        self.db = settings.storage / "images.db"
        self.index_path = settings.storage / "images.faiss"
        self.lock = FileLock(settings.storage / "library.lock", timeout=120)
        self.current: Snapshot | None = None
        with self.lock, self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO state VALUES (1, ?, 0, -1)", (settings.feature_version,))
            version = db.execute("SELECT version FROM state").fetchone()[0]
            if version != settings.feature_version:
                raise ValueError("Feature settings changed. Choose a separate storage folder and rebuild.")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.db, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _record(self, row) -> ImageRecord:
        return ImageRecord(
            row["id"], row["digest"], row["filename"], self.settings.root / row["path"], row["source"],
            row["category"], row["split"], row["width"], row["height"], row["status"], row["created_at"],
        )

    @staticmethod
    def _update(db):
        db.execute("UPDATE state SET generation = generation + 1")

    def snapshot(self, previous: Snapshot | None = None) -> Snapshot:
        with self.lock, self.connect() as db:
            generation, persisted = db.execute("SELECT generation, persisted FROM state").fetchone()
            if self.current and self.current.generation == generation:
                return self.current
            rows = db.execute("SELECT * FROM images WHERE status = 'indexed' ORDER BY id").fetchall()
            ids = np.array([row["id"] for row in rows], dtype=np.int64)
            records = tuple(self._record(row) for row in rows)
            features = squared_norms = index = None
            if rows:
                features = Features(*(np.stack([np.frombuffer(row[key], dtype="<f4") for row in rows])
                                      for key in ("deep", "texture", "colour")))
                squared_norms = np.stack([
                    np.einsum("ij,ij->i", group, group) for group in features.groups()
                ])
                dimension = sum(features.dimensions)
                if persisted == generation and self.index_path.is_file():
                    try:
                        candidate = faiss.read_index(str(self.index_path))
                        if (isinstance(candidate, faiss.IndexIDMap2) and candidate.d == dimension
                                and candidate.metric_type == faiss.METRIC_INNER_PRODUCT
                                and np.array_equal(faiss.vector_to_array(candidate.id_map), ids)):
                            index = candidate
                    except RuntimeError:
                        pass
                if index is None:
                    if (previous and previous.index is not None and len(ids) > len(previous.ids)
                            and np.array_equal(ids[:len(previous.ids)], previous.ids)):
                        index = faiss.clone_index(previous.index)
                        tail = rows[len(previous.ids):]
                        vectors = np.stack([np.frombuffer(row["combined"], dtype="<f4") for row in tail])
                        index.add_with_ids(vectors, ids[len(previous.ids):])
                    else:
                        vectors = np.stack([np.frombuffer(row["combined"], dtype="<f4") for row in rows])
                        index = make_index(vectors, ids)
                    temporary = self.index_path.with_suffix(".tmp")
                    faiss.write_index(index, str(temporary))
                    temporary.replace(self.index_path)
                    db.execute("UPDATE state SET persisted = ?", (generation,))
            self.current = Snapshot(generation, ids, records, features, squared_norms, index)
            return self.current

    def _path(self, path: Path) -> str:
        absolute = path.resolve()
        return str(absolute.relative_to(self.settings.root)) if absolute.is_relative_to(
            self.settings.root
        ) else str(absolute)

    def _store(self, db, item: InputImage, image: DecodedImage, features: Features, filename: str):
        vectors = (*features.groups(), features.fuse())
        return db.execute(
            """INSERT INTO images(digest, filename, path, source, category, split, width, height,
                                  deep, texture, colour, combined)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (image.digest, filename, self._path(item.path), item.source, item.category, item.split,
             *image.image.size, *(vector.astype("<f4").tobytes() for vector in vectors)),
        ).lastrowid

    def build(self, items: list[InputImage]) -> dict:
        counts = {"indexed": 0, "duplicate": 0, "invalid": 0, "restored": 0}
        timings = {}
        extraction_batches = []
        started = perf_counter()
        with self.lock:
            previous = self.snapshot()
            with self.connect() as db:
                known = {row["digest"]: row for row in db.execute("SELECT digest, id, path, status FROM images")}
                batch_size = self.settings.batch_size
                for offset in range(0, len(items), batch_size):
                    pending = {}
                    changed = False
                    for item in items[offset:offset+batch_size]:
                        existing = known.get(item.digest)
                        if existing and existing["status"] == "indexed" and (
                            self.settings.root / existing["path"]
                        ).is_file():
                            counts["duplicate"] += 1
                            continue
                        try:
                            decoded = read_image(item.path)
                        except InvalidImage:
                            counts["invalid"] += 1
                            continue
                        if item.digest and decoded.digest != item.digest:
                            counts["invalid"] += 1
                            continue
                        existing = known.get(decoded.digest)
                        if existing is not None:
                            old_path = self.settings.root / existing["path"]
                            if existing["status"] == "missing" or not old_path.is_file():
                                db.execute("UPDATE images SET path = ?, status = 'indexed' WHERE id = ?",
                                           (self._path(item.path), existing["id"]))
                                known[decoded.digest] = {
                                    "id": existing["id"], "path": self._path(item.path), "status": "indexed",
                                }
                                counts["restored"] += 1
                                changed = True
                            else:
                                counts["duplicate"] += 1
                        elif decoded.digest in pending:
                            counts["duplicate"] += 1
                        else:
                            pending[decoded.digest] = (item, decoded)
                    if pending:
                        tick = perf_counter()
                        batch = self.extractor.extract([decoded.image for _, decoded in pending.values()], timings)
                        extraction_batches.append((len(pending), perf_counter() - tick))
                        for index, (digest, (item, decoded)) in enumerate(pending.items()):
                            image_id = self._store(db, item, decoded, batch[index], item.path.name)
                            known[digest] = {"id": image_id, "path": self._path(item.path), "status": "indexed"}
                        counts["indexed"] += len(pending)
                        changed = True
                    if changed:
                        self._update(db)
                        db.commit()
                    if offset % (batch_size * 20) == 0:
                        print(f"Scanned {min(offset + batch_size, len(items))}/{len(items)} · "
                              f"{counts['indexed']} added", flush=True)
            index_start = perf_counter()
            self.snapshot(previous)
        return {**counts, "elapsed_seconds": perf_counter() - started,
                "index_seconds": perf_counter() - index_start,
                "feature_seconds": timings, "extraction_batches": extraction_batches}

    def add(self, content: bytes, filename: str, category: str = "Uncategorised") -> tuple[int, bool]:
        decoded = read_image(content)
        with self.lock:
            previous = self.snapshot()
            with self.connect() as db:
                existing = db.execute("SELECT * FROM images WHERE digest = ?", (decoded.digest,)).fetchone()
                if existing and existing["status"] == "indexed" and self._record(existing).path.is_file():
                    return existing["id"], False
                features = self.extractor.extract([decoded.image])[0] if existing is None else None
                directory = self.settings.storage / "uploads"
                directory.mkdir(exist_ok=True)
                path = directory / (decoded.digest + decoded.extension)
                temporary = directory / f"{uuid4().hex}.tmp"
                try:
                    temporary.write_bytes(content)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
                if existing:
                    image_id = existing["id"]
                    db.execute("UPDATE images SET path = ?, status = 'indexed' WHERE id = ?",
                               (self._path(path), image_id))
                else:
                    item = InputImage(path, "Upload", category.strip() or "Uncategorised")
                    image_id = self._store(db, item, decoded, features, Path(filename).name)
                self._update(db)
            self.snapshot(previous)
        return image_id, True

    def reconcile(self) -> int:
        with self.lock, self.connect() as db:
            rows = db.execute("SELECT id, status, path, digest FROM images").fetchall()
            updates = []
            for row in rows:
                path = self.settings.root / row["path"]
                present = path.is_file()
                if present and row["status"] == "missing":
                    try:
                        present = read_image(path).digest == row["digest"]
                    except InvalidImage:
                        present = False
                status = "indexed" if present else "missing"
                if row["status"] != status:
                    updates.append((status, row["id"]))
            if updates:
                db.executemany("UPDATE images SET status = ? WHERE id = ?", updates)
                self._update(db)
        self.snapshot()
        return len(updates)

    def search(self, query: Features, k: int, weights=DEFAULT_WEIGHTS, exclude_id=None) -> list[SearchHit]:
        weights = weights_for(weights)
        snapshot = self.snapshot()
        if snapshot.features is None or k < 1:
            return []
        if query.dimensions != snapshot.features.dimensions:
            raise ValueError("Query features are incompatible with the index.")
        query = Features(*(normalize(group) for group in query.groups()))
        query_vector = query.fuse(weights)
        if not query_vector.any():
            raise ValueError("The image has no features in the selected mode.")
        if weights == DEFAULT_WEIGHTS:
            faiss.omp_set_num_threads(1)
            size = min(len(snapshot.ids), k + (exclude_id is not None))
            while True:
                scores, ids = snapshot.index.search(query_vector[None, :], size)
                positions = np.searchsorted(snapshot.ids, ids[0])
                ranked = list(zip(positions, scores[0], strict=True))
                available = sum(snapshot.records[pos].id != exclude_id and snapshot.records[pos].path.is_file()
                                for pos in positions)
                if available >= k or size == len(snapshot.ids):
                    break
                size = min(len(snapshot.ids), size * 2)
        else:
            scores = np.zeros(len(snapshot.ids), dtype=np.float32)
            norms = np.zeros_like(scores)
            for weight, group, query_group, squared_norm in zip(
                weights, snapshot.features.groups(), query.groups(), snapshot.squared_norms, strict=True,
            ):
                if weight:
                    scores += weight * np.einsum("ij,j->i", group, query_group)
                    norms += weight * squared_norm
            query_norm = sum(w * float(group @ group) for w, group in zip(weights, query.groups(), strict=True))
            np.sqrt(norms * query_norm, out=norms)
            np.divide(scores, norms, out=scores, where=norms > 0)
            ranked = ((pos, scores[pos]) for pos in np.lexsort((snapshot.ids, -scores)))
        hits = []
        for pos, score in ranked:
            record = snapshot.records[pos]
            if record.id == exclude_id or not record.path.is_file():
                continue
            groups = tuple(float(np.clip(a[pos] @ b, -1, 1)) for a, b in zip(
                snapshot.features.groups(), query.groups(), strict=True,
            ))
            hits.append(SearchHit(record, float(np.clip(score, -1, 1)), groups))
            if len(hits) == k:
                break
        return hits
