"""Cache de pre-processamento deterministico das radiografias."""

import hashlib
import os
from pathlib import Path

from PIL import Image, __version__ as pillow_version


def cache_key(source, image_size):

    source = Path(source).resolve()
    stat = source.stat()

    identity = (
        f"letterbox_rgb_bicubic_v1|"
        f"{pillow_version}|"
        f"{source}|"
        f"{stat.st_size}|"
        f"{stat.st_mtime_ns}|"
        f"{image_size}"
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def load_cached_image(source, resize):

    source = Path(source)

    cache_root = os.environ.get("TP2_IMAGE_CACHE")

    if not cache_root:
        with Image.open(source) as original:
            image = original.convert("L").convert("RGB")

        return resize(image)

    cache_root = Path(cache_root) / str(resize.size)
    cache_root.mkdir(parents=True, exist_ok=True)

    key = cache_key(source, resize.size)
    destination = cache_root / f"{key}.png"

    if destination.is_file():

        with Image.open(destination) as cached:
            return cached.convert("RGB")

    with Image.open(source) as original:
        image = original.convert("L").convert("RGB")

    image = resize(image)

    temporary = destination.with_suffix(
        f".{os.getpid()}.tmp"
    )

    image.save(
        temporary,
        format="PNG",
        compress_level=1,
    )

    os.replace(temporary, destination)

    return image
