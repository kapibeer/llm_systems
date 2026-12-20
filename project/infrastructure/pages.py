"""Render only known rulebook pages. The user never supplies a filesystem path."""

import warnings
from functools import lru_cache
from io import BytesIO
from threading import Lock

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from infrastructure.config.settings import ROOT

_lock = Lock()
LIMIT = 10 * 1024**2


def prepare_photo(photo: bytes):
    if not photo or len(photo) > LIMIT:
        raise ValueError("Нужно одно фото JPEG или PNG до 10 МБ.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(photo), formats=["JPEG", "PNG"]) as img:
                if img.width * img.height > 25_000_000 or getattr(img, "is_animated", False):
                    raise ValueError("Слишком большое изображение или анимация.")
                img.thumbnail((2048, 2048))
                clean = ImageOps.exif_transpose(img).convert("RGB")
                out = BytesIO()
                clean.save(out, format="JPEG", quality=92)
                return out.getvalue()
    except (
        OSError,
        ValueError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError("Не удалось прочитать фото. Пришлите один JPEG или PNG до 10 МБ.") from exc


@lru_cache(maxsize=24)
def page_image(file: str, page: int):
    path = (ROOT.parent / file).resolve()
    if not path.is_relative_to((ROOT.parent / "games_rules").resolve()) or path.suffix != ".pdf":
        raise ValueError("Нет документа")
    with _lock, pdfium.PdfDocument(str(path)) as pdf:
        if not 1 <= page <= len(pdf):
            raise ValueError("Нет страницы")
        item = pdf[page - 1]
        bitmap = item.render(scale=2000 / max(item.get_size()))
        out = BytesIO()
        bitmap.to_pil().convert("RGB").save(out, format="JPEG", quality=90)
        return out.getvalue()
