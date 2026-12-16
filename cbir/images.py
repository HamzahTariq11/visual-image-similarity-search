from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import struct

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}


class InvalidImage(ValueError):
    pass


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    digest: str
    extension: str


def pixel_digest(image: Image.Image) -> str:
    digest = hashlib.sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return digest.hexdigest()


def read_image(source: bytes | Path) -> DecodedImage:
    try:
        if isinstance(source, Path):
            with source.open("rb") as handle:
                source = handle.read(MAX_BYTES + 1)
        if len(source) > MAX_BYTES:
            raise InvalidImage("Image exceeds the 25 MiB input limit.")
        with Image.open(BytesIO(source)) as opened:
            if opened.format not in FORMATS or getattr(opened, "n_frames", 1) != 1:
                raise InvalidImage("Use a single JPEG, PNG, WebP, BMP or TIFF image.")
            if opened.width * opened.height > MAX_PIXELS:
                raise InvalidImage("Image exceeds the 24 megapixel limit.")
            suffix = ".jpg" if opened.format == "JPEG" else "." + opened.format.lower()
            oriented = ImageOps.exif_transpose(opened)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                oriented = background
            image = oriented.convert("RGB")
            return DecodedImage(image, pixel_digest(image), suffix)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise InvalidImage("Image could not be read or decoded.") from error
