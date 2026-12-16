from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import pytest

from cbir.features import DEFAULT_WEIGHTS, Extractor, Features, normalize, weights_for
from cbir.images import InvalidImage, read_image
from cbir.settings import Settings


def encode(image, fmt="PNG", **kwargs):
    stream = BytesIO()
    image.save(stream, fmt, **kwargs)
    return stream.getvalue()


def test_decode_respects_orientation_and_transparency():
    image = Image.new("RGB", (20, 10), "red")
    exif = image.getexif()
    exif[274] = 6
    assert read_image(encode(image, "JPEG", exif=exif)).image.size == (10, 20)
    blank = Image.new("RGBA", (20, 10), (100, 10, 40, 0))
    assert read_image(encode(blank)).image.getpixel((0, 0)) == (255, 255, 255)


def test_corrupt_image_and_pixel_limit(monkeypatch):
    with pytest.raises(InvalidImage):
        read_image(b"corrupt picture")
    monkeypatch.setattr("cbir.images.MAX_PIXELS", 32)
    with pytest.raises(InvalidImage, match="megapixel"):
        read_image(encode(Image.new("RGB", (10, 10))))


def test_normalization_zero_and_nonfinite():
    values = normalize([[3, 4, np.nan], [np.inf, 0, 0], [1e30, 1e30, 0]])
    assert values.dtype == np.float32
    np.testing.assert_allclose(values[0], [.6, .8, 0])
    np.testing.assert_allclose(values[1], [0, 0, 0])
    np.testing.assert_allclose(np.linalg.norm(values[2]), 1)


def test_weighted_cosine_matches_channel_cosines():
    first = Features(np.array([3, 0]), np.array([2, 0]), np.array([0, 1]))
    second = Features(np.array([0, 2]), np.array([8, 0]), np.array([0, 2]))
    assert weights_for((50, 30, 20)) == pytest.approx(DEFAULT_WEIGHTS)
    assert first.fuse() @ second.fuse() == pytest.approx(.5)
    assert first.fuse((0, 100, 0)) @ second.fuse((0, 100, 0)) == pytest.approx(1)
    assert first.fuse((100, 0, 0)) @ second.fuse((100, 0, 0)) == pytest.approx(0)
    with pytest.raises(ValueError):
        first.fuse((0, 0, 0))


def test_direction_and_colour_have_separate_channels():
    extractor = Extractor(Settings())
    pattern = np.tile(np.arange(160) % 10 < 5, (160, 1)).astype(np.uint8) * 255
    vertical, horizontal = Image.fromarray(pattern), Image.fromarray(pattern.T)
    a, b = extractor.gabor(vertical), extractor.gabor(horizontal)
    assert a.shape == b.shape == (32,)
    assert np.linalg.norm(a) == pytest.approx(1)
    assert a @ b < .85
    np.testing.assert_equal(extractor.gabor(Image.new("RGB", (160, 160))), np.zeros(32))
    blue = extractor.hsv(Image.new("RGB", (20, 20), "blue"))
    red = extractor.hsv(Image.new("RGB", (20, 20), "red"))
    assert red.shape == (64,)
    assert red @ blue == pytest.approx(2 / 3)
    assert cv2.getNumThreads() == 1
