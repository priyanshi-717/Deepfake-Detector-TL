"""Immutable manifest and integrity checks for the approved local ViT."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .errors import ArtifactError

MODEL_ID = "shunda012/vit-deepfake-detector"
MODEL_REVISION = "2e4603843cfc4f3458cfe3f672cdb22869c89a3e"
MODEL_PARAMETERS = 85_800_194
IMAGE_SIZE = 224
FAKE_INDEX = 0
REAL_INDEX = 1
DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parents[2] / ".development" / "batch_3_3" / "artifacts"
)


@dataclass(frozen=True)
class Artifact:
    filename: str
    size: int
    algorithm: str
    digest: str


ARTIFACTS = (
    Artifact("config.json", 743, "git-blob", "f0ce03e96b80cee22ba0e00fc9886b2385404013"),
    Artifact(
        "preprocessor_config.json", 374, "git-blob", "f18b670009683e48cac707d9efbf1ef53a3022d2"
    ),
    Artifact(
        "model.safetensors", 343_223_968, "sha256",
        "853fe87e9224f0c3cc04f24df87790af449f49f5e7a74a1b202b569c9678a015",
    ),
)


def read_verified_artifacts(directory: Path) -> dict[str, bytes]:
    """Return the exact bytes checked, keeping parsing independent of later file changes."""
    verified = {}
    for artifact in ARTIFACTS:
        path = directory / artifact.filename
        try:
            if not path.is_file():
                raise ArtifactError(f"Missing or non-regular model artifact: {path}")
            if path.stat().st_size != artifact.size:
                raise ArtifactError(f"Size mismatch for model artifact: {path}")
            with path.open("rb") as stream:
                data = stream.read(artifact.size + 1)
        except OSError as exc:
            raise ArtifactError(f"Cannot read model artifact: {path}") from exc
        if len(data) != artifact.size:
            raise ArtifactError(f"Size mismatch for model artifact: {path}")
        if artifact.algorithm == "git-blob":
            digest = hashlib.sha1(f"blob {len(data)}\0".encode("ascii"))
        else:
            digest = hashlib.new(artifact.algorithm)
        digest.update(data)
        if digest.hexdigest() != artifact.digest:
            raise ArtifactError(f"Digest mismatch for model artifact: {path}")
        verified[artifact.filename] = data
    return verified
