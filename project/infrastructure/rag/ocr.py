"""Распознавание текста локально. Фотографии передаются через stdin."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from infrastructure.config.settings import LOCAL


class OCR:
    def __init__(self):
        if sys.platform == "darwin" and shutil.which("swiftc"):
            source = Path(__file__).with_suffix(".swift")
            folder = LOCAL / "ocr"
            folder.mkdir(parents=True, exist_ok=True)
            binary = folder / ("vision-" + hashlib.sha256(source.read_bytes()).hexdigest()[:12])
            if not binary.exists():
                subprocess.run(
                    ["swiftc", "-module-cache-path", folder / "cache", source, "-o", binary],
                    check=True,
                )
            self.name = "Apple Vision (ru-RU, en-US)"
            self.cmd = [binary]
        elif shutil.which("tesseract"):
            languages = subprocess.check_output(
                ["tesseract", "--list-langs"], text=True
            ).splitlines()
            if not {"rus", "eng"}.issubset(languages):
                raise ValueError("Установите пакеты rus и eng для Tesseract")
            self.name = "Tesseract (rus+eng)"
            self.cmd = ["tesseract", "stdin", "stdout", "-l", "rus+eng"]
        else:
            raise ValueError("Для OCR нужен Swift с Vision на macOS или Tesseract с rus и eng")

    def __call__(self, photo: bytes) -> str:
        output = subprocess.run(self.cmd, input=photo, capture_output=True, timeout=12, check=True)
        return output.stdout.decode().strip()
