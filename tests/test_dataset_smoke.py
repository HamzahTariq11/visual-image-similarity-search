from dataclasses import replace

import numpy as np
import pytest

from cbir.images import read_image
from cbir.library import Library
from cbir.settings import load_settings


def test_real_dataset_query_end_to_end():
    settings = load_settings()
    if not (settings.storage / "images.db").exists():
        pytest.skip("Build the DTD index before running the real dataset smoke test.")
    library = Library(replace(settings, device="cpu"))
    snapshot = library.snapshot()
    if not snapshot.records:
        pytest.skip("The DTD index has no records yet.")
    position = next(i for i, record in enumerate(snapshot.records) if record.source == "DTD")
    record = snapshot.records[position]
    image = read_image(record.path).image
    extracted = library.extractor.extract([image])[0]
    assert extracted.dimensions == (library.extractor.model[3].config.hidden_size, 32, 64)
    np.testing.assert_allclose(extracted.fuse(), snapshot.features[position].fuse(), atol=2e-5)
    matches = library.search(extracted, 6)
    assert matches[0].image.id == record.id
    assert matches[0].score == pytest.approx(1, abs=1e-5)
    excluded = library.search(extracted, 6, exclude_id=record.id)
    assert len(excluded) == 6
    assert all(hit.image.id != record.id and hit.image.path.is_file() for hit in excluded)
