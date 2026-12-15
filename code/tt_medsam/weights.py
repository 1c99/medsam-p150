"""Pinned location and content hash of the official MedSAM ViT-B checkpoint.

The two transformers-format HF repos do not contain this checkpoint (see eval/checkpoint_match.json),
so the pin is the official bowang-lab Google Drive file, identified by sha256. HF mirrors that host a
byte-identical copy are accepted only after the same sha256 check.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WeightPin:
    filename: str
    sha256: str
    size: int
    gdrive_file_id: str
    hf_mirror_repo: str
    hf_mirror_revision: str
    hf_mirror_filename: str


MEDSAM_VIT_B = WeightPin(
    filename="medsam_vit_b.pth",
    sha256="34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74",
    size=375049145,
    gdrive_file_id="1UAmWL88roYR7wKlnApw5Bcuzf2iQgk6_",
    hf_mirror_repo="Aniketg6/Fine-Tuned-MedSAM",
    hf_mirror_revision="674b6d7927359beb26a5aa51f76d580a9c35720a",
    hf_mirror_filename="medsam_vit_b.pth",
)

ENV_CHECKPOINT = "MEDSAM_CKPT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, pin: WeightPin = MEDSAM_VIT_B) -> Path:
    got = sha256_file(path)
    if got != pin.sha256:
        raise ValueError(f"{path}: sha256 {got} != pinned {pin.sha256}")
    return path


def resolve(pin: WeightPin = MEDSAM_VIT_B, source: str = "auto") -> Path:
    """Return a local path to the pinned checkpoint, verified by sha256.

    source: "env" ($MEDSAM_CKPT), "gdrive" (the authors' official file), "hf" (a third-party byte-identical
    mirror, convenience only), or "auto" (env if set, else gdrive). The official Drive readme says research use only.
    """
    if source == "auto":
        source = "env" if os.environ.get(ENV_CHECKPOINT) else "gdrive"
    if source == "env":
        return verify(Path(os.environ[ENV_CHECKPOINT]), pin)
    if source == "hf":
        from huggingface_hub import hf_hub_download

        return verify(Path(hf_hub_download(pin.hf_mirror_repo, pin.hf_mirror_filename, revision=pin.hf_mirror_revision)), pin)
    if source == "gdrive":
        import gdown

        out = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "medsam" / pin.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            gdown.download(id=pin.gdrive_file_id, output=str(out), quiet=True)
        return verify(out, pin)
    raise ValueError(f"unknown source {source!r}")
