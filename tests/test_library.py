from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from cbir.evaluation import metrics
from cbir.features import Features
from cbir.images import read_image
from cbir.library import InputImage, Library
from cbir.settings import Settings


class FixtureFeatures:
    def __init__(self):
        self.count = 0

    def extract(self, images, timings=None):
        self.count += len(images)
        values = np.array([image.getpixel((0, 0)) for image in images], dtype=np.float32)
        red = (values[:, 0] > 128).astype(np.float32)
        green = (values[:, 1] > 128).astype(np.float32)
        blue = (values[:, 2] > 128).astype(np.float32)
        return Features(*[np.column_stack((bit, 1 - bit)) for bit in (red, green, blue)])


def png(colour, **kwargs):
    output = BytesIO()
    Image.new("RGB", (20, 16), colour).save(output, "PNG", **kwargs)
    return output.getvalue()


@pytest.fixture
def library(tmp_path):
    settings = Settings(root=tmp_path, storage=tmp_path / "storage", batch_size=2)
    return Library(settings, FixtureFeatures())


def test_incremental_add_exact_duplicate_reopen_and_weights(library):
    first, inserted = library.add(png("red"), "red.png", "warm")
    assert inserted
    before = library.snapshot()
    second, _ = library.add(png("lime"), "green.png", "cool")
    assert first != second
    assert library.add(png("red", compress_level=0), "copy.png") == (first, False)
    assert library.extractor.count == 2
    assert before.index.ntotal == 1
    assert list(library.snapshot().ids) == [first, second]

    fresh = Library(library.settings, FixtureFeatures())
    assert fresh.snapshot().index.ntotal == 2
    assert fresh.extractor.count == 0
    record = fresh.snapshot().records[0]
    assert (record.filename, record.path.is_file(), record.category, record.width, record.height) == (
        "red.png", True, "warm", 20, 16,
    )
    query = fresh.extractor.extract([read_image(png("yellow")).image])[0]
    assert fresh.search(query, 1)[0].image.id == first
    assert fresh.search(query, 1, (0, 1, 0))[0].image.id == second
    assert fresh.search(query, 1, exclude_id=first)[0].image.id == second
    weights = (.65, .30, .05)
    expected = fresh.snapshot().features.fuse(weights) @ query.fuse(weights)
    for hit in fresh.search(query, 2, weights):
        assert hit.score == pytest.approx(expected[hit.image.id - 1], abs=1e-6)


def test_missing_file_restored_and_corrupt_index_rebuilt(library):
    first, _ = library.add(png("red"), "red.png")
    query = library.snapshot().features[0]
    path = library.snapshot().records[0].path
    path.unlink()
    assert not library.search(query, 5)
    assert library.reconcile() == 1
    assert library.snapshot().index is None
    assert library.add(png("red"), "return.png") == (first, True)
    library.index_path.write_bytes(b"broken")
    fresh = Library(library.settings, FixtureFeatures())
    assert fresh.search(query, 1)[0].image.id == first
    assert fresh.extractor.count == 0
    with pytest.raises(ValueError, match="settings changed"):
        Library(replace(library.settings, resolution=196), FixtureFeatures())


def test_repeat_build_uses_persistent_cache(library):
    path = library.settings.root / "sample.png"
    path.write_bytes(png("red"))
    corrupt = library.settings.root / "corrupt.png"
    corrupt.write_bytes(b"broken")
    items = [InputImage(path, "DTD", "woven", "train", read_image(path).digest),
             InputImage(path, "DTD", "woven", "train"),
             InputImage(corrupt, "DTD", "woven")]
    result = library.build(items)
    assert (result["indexed"], result["duplicate"], result["invalid"]) == (1, 1, 1)
    result = library.build(items)
    assert (result["indexed"], result["duplicate"], result["invalid"]) == (0, 2, 1)
    assert library.extractor.count == 1


def test_retrieval_metrics_use_full_ranking_and_relevance_count():
    result = metrics(np.array([False, True, False, True]), 2, 3)
    assert list(result) == pytest.approx([1 / 3, 1 / 2, 1 / 2, 1 / 2])
