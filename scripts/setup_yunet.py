"""Explicitly install the pinned OpenCV Zoo YuNet checkpoint."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

NAME = "face_detection_yunet_2023mar.onnx"
REVISION = "f12e12798e8314f7c074a6656816c048dcc95b7a"
DIRECTORY = f"opencv/opencv_zoo/{REVISION}/models/face_detection_yunet"
MODEL_URL = f"https://media.githubusercontent.com/media/{DIRECTORY}/{NAME}"
LICENSE_URL = f"https://raw.githubusercontent.com/{DIRECTORY}/LICENSE"
SIZE = 232_589
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def fetch(url: str, limit: int) -> bytes:
    with urlopen(url, timeout=30) as response:
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError(f"Download exceeds the size limit: {url}")
    return content


def save(path: Path, content: bytes) -> None:
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if path.stat().st_size != len(content) or path.read_bytes() != content:
            raise ValueError(f"Existing file differs from the verified download: {path}") from None


def main() -> None:
    directory = Path(__file__).resolve().parents[1] / "models" / "yunet"
    model = directory / NAME
    try:
        weights = model.read_bytes() if model.is_file() else fetch(MODEL_URL, SIZE)
        if len(weights) != SIZE or hashlib.sha256(weights).hexdigest() != SHA256:
            raise ValueError("YuNet weights do not match the official Git LFS size and SHA-256")
        license_text = fetch(LICENSE_URL, 4096)
        if not license_text.startswith(b"MIT License") or b"2020 Shiqi Yu" not in license_text:
            raise ValueError("Unexpected YuNet license notice")
        directory.mkdir(parents=True, exist_ok=True)
        save(directory / "LICENSE", license_text)
        save(model, weights)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"YuNet setup failed: {exc}") from exc
    print(f"{model} ({SIZE} bytes, SHA-256 {SHA256})")


if __name__ == "__main__":
    main()
